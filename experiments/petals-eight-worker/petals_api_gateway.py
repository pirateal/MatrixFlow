#!/usr/bin/env python3
"""HTTP/WebSocket gateway for a two-peer MatrixFlow Petals model.

Each request gets a fresh Petals KV/inference session. This avoids reusing a
remote stream after Transformers has closed it, while keeping the distributed
model, DHT connection, and routing manager alive across API requests.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from ipfs_hivemind_patch import MatrixFlowIPFSDHT

import petals.client.routing.sequence_manager as sequence_manager_module
sequence_manager_module.DHT = MatrixFlowIPFSDHT

from petals import AutoDistributedModelForCausalLM

MODEL_NAME = os.environ.get("MODEL_NAME", "bigscience/bloom-560m")
DHT_PREFIX = os.environ["MF_DHT_PREFIX"]
BOOTSTRAP = (
    "/dns/bootstrap1.petals.dev/tcp/31337/p2p/"
    "QmedTaZXmULqwspJXz44SsPZyTNKxhnnFvYRajfH7MGhCY"
)
EXPECTED_BLOCKS = int(os.environ.get("MF_EXPECTED_BLOCKS", "24"))
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "2"))
ROUTE_TIMEOUT = int(os.environ.get("MF_ROUTE_TIMEOUT", "480"))
MAX_SESSION_LENGTH = int(os.environ.get("MF_MAX_SESSION_LENGTH", "64"))
TORCH_THREADS = max(1, int(os.environ.get("MFC_TORCH_THREADS", "1")))

runtime: dict = {
    "ready": False,
    "model": None,
    "tokenizer": None,
    "manager": None,
    "workers": [],
    "remote_blocks": 0,
    "started_at": None,
    "last_metrics": None,
    "request_count": 0,
    "warmup_seconds": None,
}
petals_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="matrixflow-petals")
generation_lock = asyncio.Lock()


def _is_online(server_info) -> bool:
    state = getattr(server_info, "state", None)
    name = getattr(state, "name", str(state)).upper()
    return name.endswith("ONLINE") or name == "ONLINE"


def _inspect_routes(manager):
    block_infos = manager.state.sequence_info.block_infos
    missing = []
    workers = {}
    for block_index, block_info in enumerate(block_infos):
        online = []
        for peer_id, server_info in block_info.servers.items():
            if not _is_online(server_info):
                continue
            key = str(peer_id)
            item = workers.setdefault(
                key,
                {
                    "name": getattr(server_info, "public_name", None) or key,
                    "peer_id": key,
                    "blocks": [],
                },
            )
            item["blocks"].append(block_index)
            online.append(key)
        if not online:
            missing.append(block_index)
    worker_list = sorted(
        workers.values(),
        key=lambda item: min(item["blocks"]) if item["blocks"] else 999,
    )
    return len(block_infos), missing, worker_list


def _load_distributed_model():
    torch.set_num_threads(TORCH_THREADS)
    torch.set_num_interop_threads(1)
    print(
        f"MFC_API_MODEL_LOAD=START model={MODEL_NAME} torch_threads={TORCH_THREADS} "
        f"cpu_count={os.cpu_count()}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoDistributedModelForCausalLM.from_pretrained(
        MODEL_NAME,
        initial_peers=[BOOTSTRAP],
        dht_prefix=DHT_PREFIX,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    # Petals exposes the remote sequential block container as transformer.h
    # for both DistributedBloom and DistributedLlama models.
    remote_layers = model.transformer.h
    manager = remote_layers.sequence_manager
    if not manager._thread.is_alive():
        manager._thread.start()
    print("MFC_API_ROUTE_MANAGER_THREAD=STARTED", flush=True)

    deadline = time.monotonic() + ROUTE_TIMEOUT
    last_snapshot = (0, list(range(EXPECTED_BLOCKS)), [])
    while time.monotonic() < deadline:
        manager.update(wait=True)
        block_count, missing, workers = _inspect_routes(manager)
        last_snapshot = (block_count, missing, workers)
        print(
            f"MFC_API_ROUTE_STATUS blocks={block_count}/{EXPECTED_BLOCKS} "
            f"missing={missing} peers={len(workers)}",
            flush=True,
        )
        if (
            block_count == EXPECTED_BLOCKS
            and not missing
            and len(workers) == EXPECTED_WORKERS
        ):
            break
        time.sleep(5)
    else:
        block_count, missing, workers = last_snapshot
        raise RuntimeError(
            f"Petals route timeout: blocks={block_count}/{EXPECTED_BLOCKS}, "
            f"missing={missing}, workers={len(workers)}/{EXPECTED_WORKERS}"
        )

    manager.config.request_timeout = 120
    manager.config.max_retries = 1
    manager.config.ping_timeout = 5

    # Verify the full distributed route before declaring the HTTP API ready.
    hidden_size = int(model.config.hidden_size)
    warmup_input = torch.randn(1, 1, hidden_size, dtype=torch.float32)
    print(
        f"MFC_API_DIRECT_RPC_WARMUP=START shape={tuple(warmup_input.shape)}",
        flush=True,
    )
    warmup_start = time.perf_counter()
    with torch.inference_mode():
        warmup_output = remote_layers(warmup_input)
    warmup_seconds = time.perf_counter() - warmup_start
    if tuple(warmup_output.shape) != tuple(warmup_input.shape):
        raise RuntimeError(
            f"Direct RPC warmup shape mismatch: {tuple(warmup_output.shape)}"
        )
    if not torch.isfinite(warmup_output).all():
        raise RuntimeError("Direct RPC warmup returned NaN/Inf")
    runtime["warmup_seconds"] = warmup_seconds
    print(
        f"MFC_API_DIRECT_RPC_WARMUP=PASS seconds={warmup_seconds:.6f}",
        flush=True,
    )

    runtime.update(
        {
            "model": model,
            "tokenizer": tokenizer,
            "manager": manager,
            "workers": workers,
            "remote_blocks": block_count,
            "ready": True,
            "started_at": time.time(),
        }
    )
    print(
        f"MFC_API_READY=PASS model={MODEL_NAME} blocks={block_count} "
        f"workers={len(workers)}",
        flush=True,
    )


def _generate_tokens(prompt: str, max_new_tokens: int, on_token=None) -> dict:
    """Greedy decode through Petals with one fresh KV session per request.

    Use Petals' supported generate(session=...) path for every one-token step.
    This is the exact path validated by the earlier two-peer token-generation
    experiment; calling model.forward() directly bypassed generation setup and
    failed the remote task-size validation in the latest API test.
    """
    if not runtime["ready"]:
        raise RuntimeError("Petals gateway is not ready")

    tokenizer = runtime["tokenizer"]
    model = runtime["model"]
    generation_start = time.perf_counter()
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Only one prompt sequence is supported per request")

    prompt_tokens = int(input_ids.shape[1])
    session_length = prompt_tokens + int(max_new_tokens)
    if session_length > MAX_SESSION_LENGTH:
        raise ValueError(
            f"Prompt plus requested output is {session_length} tokens; "
            f"worker KV limit is {MAX_SESSION_LENGTH}"
        )

    print(
        f"MFC_API_REQUEST=START model={MODEL_NAME} prompt_tokens={prompt_tokens} "
        f"max_new_tokens={max_new_tokens} session_length={session_length}",
        flush=True,
    )
    generated_ids = input_ids.clone()
    step_latencies = []
    first_token_seconds = None

    with model.inference_session(max_length=session_length) as session:
        for step in range(max_new_tokens):
            step_input = input_ids if step == 0 else None
            step_start = time.perf_counter()
            with torch.inference_mode():
                step_output = model.generate(
                    step_input,
                    max_new_tokens=1,
                    do_sample=False,
                    use_cache=True,
                    session=session,
                )

            if (
                not isinstance(step_output, torch.Tensor)
                or step_output.ndim != 2
                or step_output.shape[0] != 1
                or step_output.shape[1] < 1
            ):
                raise RuntimeError(
                    f"Decode step {step + 1} returned invalid output shape "
                    f"{getattr(step_output, 'shape', None)}"
                )

            next_token = step_output[:, -1:]
            generated_ids = torch.cat((generated_ids, next_token), dim=1)
            token_id = int(next_token.item())
            elapsed = time.perf_counter() - step_start
            step_latencies.append(elapsed)
            if first_token_seconds is None:
                first_token_seconds = time.perf_counter() - generation_start

            decoded_piece = tokenizer.decode(
                next_token[0], skip_special_tokens=False
            )
            if on_token is not None:
                on_token(
                    {
                        "step": step + 1,
                        "token_id": token_id,
                        "text": decoded_piece,
                        "latency_seconds": elapsed,
                    }
                )

            if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
                break

    total_seconds = time.perf_counter() - generation_start
    generated_tokens = int(generated_ids.shape[1] - input_ids.shape[1])
    decode_latencies = step_latencies[1:]
    end_to_end_tps = generated_tokens / total_seconds if total_seconds > 0 else 0.0
    decode_tps = (
        len(decode_latencies) / sum(decode_latencies)
        if decode_latencies and sum(decode_latencies) > 0
        else None
    )
    result = {
        "model": MODEL_NAME,
        "model_type": getattr(model.config, "model_type", None),
        "hidden_size": int(model.config.hidden_size),
        "transformer_layers": int(
            getattr(model.config, "num_hidden_layers", EXPECTED_BLOCKS)
        ),
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "generated_text": tokenizer.decode(
            generated_ids[0], skip_special_tokens=True
        ),
        "generated_tokens": generated_tokens,
        "generation_seconds": total_seconds,
        "time_to_first_token_seconds": first_token_seconds,
        "end_to_end_tokens_per_second": end_to_end_tps,
        "decode_only_tokens_per_second": decode_tps,
        "decode_step_seconds": step_latencies,
        "decode_latency_median_seconds": (
            sorted(decode_latencies)[len(decode_latencies) // 2]
            if decode_latencies else None
        ),
        "workers": runtime["workers"],
        "remote_blocks": runtime["remote_blocks"],
        "torch_threads": TORCH_THREADS,
        "transport": "Hivemind DHT + MatrixFlow static relay",
        "kv_session_policy": "fresh-per-request",
    }
    runtime["request_count"] += 1
    runtime["last_metrics"] = result
    Path("petals_api_last_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"MFC_API_GENERATION=PASS tokens={generated_tokens} "
        f"end_to_end_tps={end_to_end_tps:.4f} decode_tps={decode_tps}",
        flush=True,
    )
    return result


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)
    max_new_tokens: int = Field(default=32, ge=1, le=48)


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(petals_executor, _load_distributed_model)
    yield
    runtime["ready"] = False
    manager = runtime.get("manager")
    if manager is not None:
        try:
            manager.shutdown()
        except Exception as exc:
            print(f"MFC_API_MANAGER_SHUTDOWN={type(exc).__name__}: {exc}", flush=True)
        try:
            manager.dht.shutdown()
            manager.dht.join()
        except Exception as exc:
            print(f"MFC_API_DHT_SHUTDOWN={type(exc).__name__}: {exc}", flush=True)
    petals_executor.shutdown(wait=True, cancel_futures=True)
    print("MFC_API_SHUTDOWN=PASS", flush=True)


app = FastAPI(
    title="MatrixFlow Petals Inference API",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ready" if runtime["ready"] else "starting",
        "model": MODEL_NAME,
        "workers": len(runtime["workers"]),
        "remote_blocks": runtime["remote_blocks"],
        "expected_workers": EXPECTED_WORKERS,
        "expected_blocks": EXPECTED_BLOCKS,
        "kv_session_policy": "fresh-per-request",
        "max_session_length": MAX_SESSION_LENGTH,
        "torch_threads": TORCH_THREADS,
        "cpu_count": os.cpu_count(),
        "warmup_seconds": runtime["warmup_seconds"],
    }


@app.get("/workers")
async def workers():
    return {
        "count": len(runtime["workers"]),
        "remote_blocks": runtime["remote_blocks"],
        "workers": runtime["workers"],
    }


@app.get("/metrics")
async def metrics():
    return {
        "request_count": runtime["request_count"],
        "last_request": runtime["last_metrics"],
    }


@app.post("/reset")
async def reset():
    if not runtime["ready"]:
        raise HTTPException(status_code=503, detail="gateway is not ready")
    return {
        "status": "ready",
        "session_policy": "fresh-per-request",
        "detail": "Each generation request starts with an empty KV cache.",
    }


@app.post("/generate")
async def generate(request: GenerateRequest):
    if not runtime["ready"]:
        raise HTTPException(status_code=503, detail="gateway is not ready")
    loop = asyncio.get_running_loop()
    async with generation_lock:
        result = await loop.run_in_executor(
            petals_executor, _generate_tokens, request.prompt, request.max_new_tokens
        )
    print(
        "MFC_API_HTTP_GENERATION=PASS "
        f"tokens={result['generated_tokens']} "
        f"end_to_end_tps={result['end_to_end_tokens_per_second']:.4f} "
        f"decode_tps={result['decode_only_tokens_per_second']}",
        flush=True,
    )
    return result


@app.websocket("/generate/stream")
async def generate_stream(websocket: WebSocket):
    await websocket.accept()
    if not runtime["ready"]:
        await websocket.send_json({"type": "error", "error": "gateway is not ready"})
        await websocket.close(code=1013)
        return
    try:
        request_data = await websocket.receive_json()
        request = GenerateRequest(**request_data)
        loop = asyncio.get_running_loop()
        token_queue: asyncio.Queue = asyncio.Queue()

        def publish_token(event):
            loop.call_soon_threadsafe(
                token_queue.put_nowait, {"type": "token", **event}
            )

        async with generation_lock:
            finished = object()

            def run_generation():
                try:
                    return _generate_tokens(
                        request.prompt, request.max_new_tokens, publish_token
                    )
                finally:
                    loop.call_soon_threadsafe(token_queue.put_nowait, finished)

            future = loop.run_in_executor(petals_executor, run_generation)
            while True:
                event = await token_queue.get()
                if event is finished:
                    break
                await websocket.send_json(event)
            result = await future
            await websocket.send_json({"type": "complete", "result": result})
            print(
                "MFC_API_WEBSOCKET_GENERATION=PASS "
                f"tokens={result['generated_tokens']} "
                f"end_to_end_tps={result['end_to_end_tokens_per_second']:.4f} "
                f"decode_tps={result['decode_only_tokens_per_second']}",
                flush=True,
            )
    except WebSocketDisconnect:
        print("MFC_API_WEBSOCKET=CLIENT_DISCONNECTED", flush=True)
    except Exception as exc:
        print(f"MFC_API_WEBSOCKET_ERROR={type(exc).__name__}: {exc}", flush=True)
        try:
            await websocket.send_json({"type": "error", "error": str(exc)})
            await websocket.close(code=1011)
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.environ.get("MFC_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("MFC_API_PORT", "8000")),
        log_level="info",
    )
