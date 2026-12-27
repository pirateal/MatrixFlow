#!/usr/bin/env python3
"""HTTP/WebSocket gateway for a two-peer MatrixFlow Petals model.

The gateway owns one persistent Petals KV/inference session. HTTP requests and
WebSocket streams continue the same conversation until the caller invokes
/reset or the gateway process restarts. A single executor thread owns all Petals
session operations so its Hivemind event-loop context remains consistent.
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
from transformers.generation.streamers import BaseStreamer

from ipfs_hivemind_patch import MatrixFlowIPFSDHT

import petals.client.routing.sequence_manager as sequence_manager_module
sequence_manager_module.DHT = MatrixFlowIPFSDHT

from petals import AutoDistributedModelForCausalLM

MODEL_NAME = os.environ.get("MODEL_NAME", "bigscience/bloom-560m")
MODEL_DTYPE = os.environ.get("MODEL_DTYPE", "float32").lower()
TORCH_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
if MODEL_DTYPE not in TORCH_DTYPE_MAP:
    raise ValueError(f"Unsupported MODEL_DTYPE={MODEL_DTYPE!r}; choose {sorted(TORCH_DTYPE_MAP)}")
MODEL_TORCH_DTYPE = TORCH_DTYPE_MAP[MODEL_DTYPE]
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
    "session": None,
    "session_context": None,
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
        f"MFC_API_MODEL_LOAD=START model={MODEL_NAME} dtype={MODEL_DTYPE} "
        f"torch_threads={TORCH_THREADS} cpu_count={os.cpu_count()}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoDistributedModelForCausalLM.from_pretrained(
        MODEL_NAME,
        initial_peers=[BOOTSTRAP],
        dht_prefix=DHT_PREFIX,
        torch_dtype=MODEL_TORCH_DTYPE,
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
    warmup_input = torch.randn(1, 1, hidden_size, dtype=MODEL_TORCH_DTYPE)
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

    # Open one remote KV session for this gateway process. Keeping the same
    # Petals rpc_inference streams open avoids repeated server-side KV allocation
    # and release between HTTP requests (which was failing on some CPU workers).
    session_context = model.inference_session(max_length=MAX_SESSION_LENGTH)
    inference_session = session_context.__enter__()
    runtime.update(
        {
            "model": model,
            "tokenizer": tokenizer,
            "manager": manager,
            "session": inference_session,
            "session_context": session_context,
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


class _TokenCallbackStreamer:
    """Minimal Transformers streamer that reports newly generated token IDs."""

    def __init__(self, tokenizer, generation_start: float, callback=None):
        self.tokenizer = tokenizer
        self.generation_start = generation_start
        self.callback = callback
        self.skip_prompt = True
        self.token_ids: list[int] = []
        self.step_latencies: list[float] = []
        self.first_token_seconds: float | None = None
        self.last_token_time = generation_start

    def put(self, value):
        # GenerationMixin calls put(prompt_ids) once before decoding. Ignore it.
        if self.skip_prompt:
            self.skip_prompt = False
            return

        values = value.detach().to("cpu").reshape(-1).tolist()
        for raw_token_id in values:
            now = time.perf_counter()
            token_id = int(raw_token_id)
            latency = max(0.0, now - self.last_token_time)
            self.last_token_time = now
            self.token_ids.append(token_id)
            self.step_latencies.append(latency)
            if self.first_token_seconds is None:
                self.first_token_seconds = now - self.generation_start

            if self.callback is not None:
                self.callback(
                    {
                        "step": len(self.token_ids),
                        "token_id": token_id,
                        "text": self.tokenizer.decode(
                            [token_id], skip_special_tokens=False
                        ),
                        "latency_seconds": latency,
                    }
                )

    def end(self):
        return None


class _TimingTokenStreamer(BaseStreamer):
    """Capture generated token IDs and publish them without blocking Petals."""

    def __init__(self, tokenizer, on_token=None):
        self.tokenizer = tokenizer
        self.on_token = on_token
        self.prompt_seen = False
        self.token_ids = []
        self.step_latencies = []
        self.started_at = time.perf_counter()
        self.last_token_at = self.started_at
        self.first_token_seconds = None

    def put(self, value):
        # Transformers sends the prompt to the streamer once before decoding.
        # The next put() calls are the actual generated token(s).
        if not self.prompt_seen:
            self.prompt_seen = True
            return

        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        token_values = value.detach().to("cpu").reshape(-1).tolist()
        for raw_token_id in token_values:
            token_id = int(raw_token_id)
            now = time.perf_counter()
            elapsed = now - self.last_token_at
            if self.first_token_seconds is None:
                self.first_token_seconds = now - self.started_at
            self.last_token_at = now
            self.token_ids.append(token_id)
            self.step_latencies.append(elapsed)
            if self.on_token is not None:
                self.on_token(
                    {
                        "step": len(self.token_ids),
                        "token_id": token_id,
                        "text": self.tokenizer.decode(
                            [token_id], skip_special_tokens=False
                        ),
                        "latency_seconds": elapsed,
                    }
                )

    def end(self):
        return None


def _generate_tokens(prompt: str, max_new_tokens: int, on_token=None) -> dict:
    """Run one native Hugging Face generation call over a persistent Petals session."""
    if not runtime["ready"]:
        raise RuntimeError("Petals gateway is not ready")

    tokenizer = runtime["tokenizer"]
    model = runtime["model"]
    session = runtime.get("session")
    if session is None or getattr(session, "_closed", False):
        raise RuntimeError("Petals KV session is not available")

    generation_start = time.perf_counter()
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Only one prompt sequence is supported per request")

    prompt_tokens = int(input_ids.shape[1])
    session_position_start = int(session.position)
    required_length = session_position_start + prompt_tokens + int(max_new_tokens)
    if required_length > MAX_SESSION_LENGTH:
        raise ValueError(
            f"Conversation KV capacity exceeded: position={session_position_start}, "
            f"prompt={prompt_tokens}, requested_output={max_new_tokens}, "
            f"max={MAX_SESSION_LENGTH}. Call POST /reset."
        )

    streamer = _TimingTokenStreamer(tokenizer, on_token=on_token)
    print(
        f"MFC_API_REQUEST=START model={MODEL_NAME} "
        f"position={session_position_start} prompt_tokens={prompt_tokens} "
        f"max_new_tokens={max_new_tokens} capacity={MAX_SESSION_LENGTH} "
        f"decode_mode=single-generate-stream",
        flush=True,
    )
    try:
        with torch.inference_mode():
            generated_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                session=session,
                streamer=streamer,
            )
    except Exception as exc:
        print(
            f"MFC_API_GENERATION_ERROR={type(exc).__name__}: {exc} "
            f"streamed_tokens={len(streamer.token_ids)} "
            f"session_position={session.position}",
            flush=True,
        )
        raise

    if (
        not isinstance(generated_ids, torch.Tensor)
        or generated_ids.ndim != 2
        or generated_ids.shape[0] != 1
        or generated_ids.shape[1] < prompt_tokens
    ):
        raise RuntimeError(
            f"Petals generate returned invalid sequence shape "
            f"{getattr(generated_ids, 'shape', None)}"
        )

    generated_tokens = int(generated_ids.shape[1] - prompt_tokens)
    if generated_tokens != len(streamer.token_ids):
        raise RuntimeError(
            f"Streamer count {len(streamer.token_ids)} differs from generation "
            f"output token count {generated_tokens}"
        )

    total_seconds = time.perf_counter() - generation_start
    decode_latencies = streamer.step_latencies[1:]
    end_to_end_tps = generated_tokens / total_seconds if total_seconds > 0 else 0.0
    decode_tps = (
        len(decode_latencies) / sum(decode_latencies)
        if decode_latencies and sum(decode_latencies) > 0
        else None
    )
    session_position_end = int(session.position)
    result = {
        "model": MODEL_NAME,
        "model_dtype": MODEL_DTYPE,
        "model_type": getattr(model.config, "model_type", None),
        "model_dtype": MODEL_DTYPE,
        "hidden_size": int(model.config.hidden_size),
        "transformer_layers": int(
            getattr(model.config, "num_hidden_layers", EXPECTED_BLOCKS)
        ),
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "generated_text": tokenizer.decode(generated_ids[0], skip_special_tokens=True),
        "generated_tokens": generated_tokens,
        "generation_seconds": total_seconds,
        "time_to_first_token_seconds": streamer.first_token_seconds,
        "end_to_end_tokens_per_second": end_to_end_tps,
        "decode_only_tokens_per_second": decode_tps,
        "decode_step_seconds": streamer.step_latencies,
        "decode_latency_median_seconds": (
            sorted(decode_latencies)[len(decode_latencies) // 2]
            if decode_latencies else None
        ),
        "workers": runtime["workers"],
        "remote_blocks": runtime["remote_blocks"],
        "torch_threads": TORCH_THREADS,
        "transport": "Hivemind DHT + MatrixFlow static relay",
        "kv_session_policy": "persistent-per-gateway-conversation",
        "conversation_position_start": session_position_start,
        "conversation_position_end": session_position_end,
        "conversation_capacity": MAX_SESSION_LENGTH,
        "generation_api_calls": 1,
    }
    runtime["request_count"] += 1
    runtime["last_metrics"] = result
    Path("petals_api_last_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"MFC_API_GENERATION=PASS tokens={generated_tokens} "
        f"position={session_position_start}->{session_position_end} "
        f"end_to_end_tps={end_to_end_tps:.4f} decode_tps={decode_tps}",
        flush=True,
    )
    return result

def _reset_inference_session() -> dict:
    """Close and recreate the persistent Petals session on its owning thread."""
    old_context = runtime.get("session_context")
    if old_context is not None:
        old_context.__exit__(None, None, None)

    new_context = runtime["model"].inference_session(max_length=MAX_SESSION_LENGTH)
    new_session = new_context.__enter__()
    runtime["session_context"] = new_context
    runtime["session"] = new_session
    runtime["last_metrics"] = None
    print("MFC_API_SESSION_RESET=PASS", flush=True)
    return {
        "status": "reset",
        "session_policy": "persistent-per-gateway-conversation",
        "conversation_position": int(new_session.position),
        "max_session_length": MAX_SESSION_LENGTH,
    }

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)
    max_new_tokens: int = Field(default=32, ge=1, le=48)


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(petals_executor, _load_distributed_model)
    yield
    runtime["ready"] = False
    session_context = runtime.get("session_context")
    if session_context is not None:
        try:
            await loop.run_in_executor(
                petals_executor, session_context.__exit__, None, None, None
            )
        except Exception as exc:
            print(f"MFC_API_SESSION_SHUTDOWN={type(exc).__name__}: {exc}", flush=True)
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
        "model_dtype": MODEL_DTYPE,
        "workers": len(runtime["workers"]),
        "remote_blocks": runtime["remote_blocks"],
        "expected_workers": EXPECTED_WORKERS,
        "expected_blocks": EXPECTED_BLOCKS,
        "kv_session_policy": "persistent-per-gateway-conversation",
        "conversation_position": (
            int(runtime["session"].position) if runtime.get("session") is not None else 0
        ),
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
        "conversation_position": (
            int(runtime["session"].position) if runtime.get("session") is not None else 0
        ),
        "conversation_capacity": MAX_SESSION_LENGTH,
    }


@app.post("/reset")
async def reset():
    if not runtime["ready"]:
        raise HTTPException(status_code=503, detail="gateway is not ready")
    loop = asyncio.get_running_loop()
    async with generation_lock:
        return await loop.run_in_executor(petals_executor, _reset_inference_session)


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
