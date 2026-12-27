#!/usr/bin/env python3
"""Generate with the original Petals client over MatrixFlow's IPFS-bootstrap bridge.

KV-cache diagnostics are emitted per prefill/decode RPC. The paired worker wrapper traces server-side inference RPC dispatch.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ipfs_hivemind_patch import MatrixFlowIPFSDHT

# RemoteSequenceManager creates its Hivemind DHT from this module-level symbol.
# Patch only the DHT transport constructor; keep Petals' model/client implementation.
import petals.client.routing.sequence_manager as sequence_manager_module
sequence_manager_module.DHT = MatrixFlowIPFSDHT

from petals import AutoDistributedModelForCausalLM

from petals.client.inference_session import _ServerInferenceSession


async def _matrixflow_trace_inference_inputs(queue, input_timeout=None):
    """Log whether Petals actually yields each queued request into its P2P stream."""
    sequence = 0
    while True:
        print(
            f"MFC_CLIENT_STREAM_WAIT sequence={sequence + 1}",
            flush=True,
        )
        request = await asyncio.wait_for(queue.get(), input_timeout)
        sequence += 1
        print(
            f"MFC_CLIENT_STREAM_YIELD sequence={sequence} "
            f"uid={request.uid!r} tensors={len(request.tensors)} "
            f"metadata_bytes={len(request.metadata)}",
            flush=True,
        )
        yield request
        if not request.uid and not request.tensors:
            print("MFC_CLIENT_STREAM_END=PASS", flush=True)
            break


# Keep Petals' session logic intact; instrument only its queue-to-stream adapter.
_ServerInferenceSession._read_inputs_from_queue = staticmethod(
    _matrixflow_trace_inference_inputs
)
print("MFC_CLIENT_STREAM_DIAGNOSTICS=INSTALLED", flush=True)



MODEL_NAME = os.environ.get("MODEL_NAME", "bigscience/bloom-560m")
DHT_PREFIX = os.environ["MF_DHT_PREFIX"]
BOOTSTRAP = (
    "/dns/bootstrap1.petals.dev/tcp/31337/p2p/"
    "QmedTaZXmULqwspJXz44SsPZyTNKxhnnFvYRajfH7MGhCY"
)
EXPECTED_BLOCKS = int(os.environ.get("MF_EXPECTED_BLOCKS", "24"))
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "2"))
ROUTE_TIMEOUT = int(os.environ.get("MF_ROUTE_TIMEOUT", "420"))


def is_online(server_info) -> bool:
    state = getattr(server_info, "state", None)
    name = getattr(state, "name", str(state)).upper()
    return name.endswith("ONLINE") or name == "ONLINE"


def inspect_routes(manager):
    block_infos = manager.state.sequence_info.block_infos
    missing_blocks = []
    workers = {}
    for block_index, block_info in enumerate(block_infos):
        online_here = []
        for peer_id, server_info in block_info.servers.items():
            if not is_online(server_info):
                continue
            peer_key = str(peer_id)
            entry = workers.setdefault(
                peer_key,
                {
                    "name": getattr(server_info, "public_name", None) or peer_key,
                    "blocks": [],
                    "start": getattr(server_info, "start_block", None),
                    "end": getattr(server_info, "end_block", None),
                },
            )
            entry["blocks"].append(block_index)
            online_here.append(peer_key)
        if not online_here:
            missing_blocks.append(block_index)
    return len(block_infos), missing_blocks, workers


def main() -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    print("MODEL=" + MODEL_NAME, flush=True)
    print("DHT_PREFIX=" + DHT_PREFIX, flush=True)
    print("DHT_TRANSPORT=IPFS_BOOTSTRAP_WITH_PETALS_INITIAL_PEERS", flush=True)
    print("TORCH_THREADS=1", flush=True)

    print("TOKENIZER_LOAD=START", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("TOKENIZER_LOAD=PASS", flush=True)
    print("DISTRIBUTED_MODEL_LOAD=START", flush=True)
    model = AutoDistributedModelForCausalLM.from_pretrained(
        MODEL_NAME,
        initial_peers=[BOOTSTRAP],
        dht_prefix=DHT_PREFIX,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    print("DISTRIBUTED_MODEL_LOAD=PASS", flush=True)

    manager = model.transformer.h.sequence_manager
    print("ROUTE_MANAGER_CREATED=PASS", flush=True)

    # Petals RemoteSequenceManager.update(wait=True) only signals its
    # background update thread; it does not start that thread. Normally
    # make_sequence() starts it first, but this diagnostic client inspects
    # raw route state instead. Start the same thread explicitly before
    # requesting the first synchronous refresh, otherwise ready.wait()
    # blocks forever and the client never discovers any model blocks.
    if not manager._thread.is_alive():
        manager._thread.start()
    print("ROUTE_MANAGER_THREAD_STARTED=PASS", flush=True)

    deadline = time.monotonic() + ROUTE_TIMEOUT
    last_snapshot = None
    while time.monotonic() < deadline:
        print("ROUTE_REFRESH=START", flush=True)
        manager.update(wait=True)
        block_count, missing, workers = inspect_routes(manager)
        last_snapshot = (block_count, missing, workers)
        names = sorted({entry["name"] for entry in workers.values()})
        print(
            f"ROUTE_STATUS blocks={block_count}/{EXPECTED_BLOCKS} "
            f"missing={missing} peer_count={len(workers)} workers={names}",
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
        block_count, missing, workers = last_snapshot or (0, list(range(EXPECTED_BLOCKS)), {})
        raise RuntimeError(
            f"Expected {EXPECTED_BLOCKS} online blocks from {EXPECTED_WORKERS} workers; "
            f"found blocks={block_count}, missing={missing}, peers={len(workers)}"
        )

    print("REMOTE_BLOCK_COVERAGE=" + str(EXPECTED_BLOCKS) + "/" + str(EXPECTED_BLOCKS), flush=True)
    print("REMOTE_WORKER_COUNT=" + str(len(workers)), flush=True)
    for peer_id, details in sorted(
        workers.items(), key=lambda item: min(item[1]["blocks"]) if item[1]["blocks"] else 999
    ):
        print(
            "REMOTE_WORKER "
            + json.dumps(
                {
                    "name": details["name"],
                    "peer_id": peer_id,
                    "blocks": sorted(details["blocks"]),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    # First isolate Petals' actual remote-forward RPC from tokenizer/generation logic.
    # Workers are deliberately configured with --max_batch_size 1, so use one
    # sequence position here. Petals counts sequence positions toward task size;
    # a two-token input is rejected before the remote handler can execute.
    # This still traverses both 12-block spans without sampling or decoding.
    manager.config.request_timeout = 120
    manager.config.max_retries = 1
    manager.config.ping_timeout = 5
    hidden_size = int(model.config.hidden_size)
    test_inputs = torch.randn(1, 1, hidden_size, dtype=torch.float32)
    print(
        f"DIRECT_RPC_TEST=START shape={tuple(test_inputs.shape)} "
        f"hidden_size={hidden_size} request_timeout={manager.config.request_timeout}s",
        flush=True,
    )
    rpc_start = time.perf_counter()
    with torch.inference_mode():
        rpc_outputs = model.transformer.h(test_inputs)
    rpc_elapsed = time.perf_counter() - rpc_start
    if not isinstance(rpc_outputs, torch.Tensor):
        raise RuntimeError(f"Remote forward returned {type(rpc_outputs)!r}, not a tensor")
    if tuple(rpc_outputs.shape) != tuple(test_inputs.shape):
        raise RuntimeError(
            f"Remote forward shape mismatch: expected {tuple(test_inputs.shape)}, "
            f"got {tuple(rpc_outputs.shape)}"
        )
    if not torch.isfinite(rpc_outputs).all():
        raise RuntimeError("Remote forward returned NaN or Inf values")

    metrics = {
        "model": MODEL_NAME,
        "transport": "Hivemind DHT + MatrixFlow static relay",
        "dht_prefix": DHT_PREFIX,
        "workers": len(workers),
        "remote_blocks": EXPECTED_BLOCKS,
        "test": "full-sequence synthetic hidden-state forward",
        "input_shape": list(test_inputs.shape),
        "output_shape": list(rpc_outputs.shape),
        "rpc_seconds": rpc_elapsed,
        "request_timeout_seconds": manager.config.request_timeout,
        "torch_threads": 1,
    }
    Path("petals_distributed_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DIRECT_RPC_TEST=PASS output_shape={tuple(rpc_outputs.shape)}", flush=True)
    print(f"DIRECT_RPC_SECONDS={rpc_elapsed:.6f}", flush=True)
    print("DISTRIBUTED_PETALS_FORWARD=PASS", flush=True)

    if os.environ.get("MFC_RUN_RAW_STREAM_PROBE") == "1":
        from hivemind.moe.client.remote_expert_worker import RemoteExpertWorker
        raw_peer_id = next(iter(manager.state.sequence_info.block_infos[0].servers))
        raw_payload = b"MFCPING1"

        async def _run_raw_stream_probe():
            p2p = manager.state.p2p
            stream_info, reader, writer = await p2p.call_binary_stream_handler(
                raw_peer_id, "MatrixFlowStreamProbe.echo"
            )
            print(
                f"MFC_CLIENT_RAW_ECHO_STREAM=OPEN peer={stream_info.peer_id} addr={stream_info.addr}",
                flush=True,
            )
            try:
                writer.write(raw_payload)
                await writer.drain()
                print("MFC_CLIENT_RAW_ECHO_SEND=PASS bytes=8", flush=True)
                response = await asyncio.wait_for(reader.readexactly(17), timeout=15)
                if response != b"MFC_ECHO:" + raw_payload:
                    raise RuntimeError(f"Unexpected raw echo payload: {response!r}")
                print("MFC_CLIENT_RAW_ECHO_RECEIVE=PASS bytes=17", flush=True)
            finally:
                writer.close()
                await writer.wait_closed()

        print("MFC_CLIENT_RAW_ECHO=START", flush=True)
        RemoteExpertWorker.run_coroutine(_run_raw_stream_probe())
        print("MFC_CLIENT_RAW_ECHO=PASS", flush=True)


    # Use Petals' explicit InferenceSession. It keeps KV caches on each
    # remote worker between calls. Request one token per call so a failure
    # identifies the exact decode step instead of timing out inside generate().
    prompt = "The"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids[:, :1]
    generated_ids = input_ids.clone()
    max_new_tokens = int(os.environ.get("MF_GENERATION_TOKENS", "20"))
    if max_new_tokens < 1:
        raise ValueError("MF_GENERATION_TOKENS must be at least 1")
    session_max_length = input_ids.shape[1] + max_new_tokens
    if session_max_length > 64:
        raise ValueError(
            f"Requested KV session length {session_max_length} exceeds worker limit 64"
        )
    print(
        f"KV_SESSION=START max_length={session_max_length} "
        f"prompt_shape={tuple(input_ids.shape)}",
        flush=True,
    )
    generation_start = time.perf_counter()
    decode_step_seconds = []
    first_token_seconds = None
    with model.inference_session(max_length=session_max_length) as session:
        for step in range(max_new_tokens):
            step_start = time.perf_counter()
            step_input = input_ids if step == 0 else None
            print(
                f"KV_DECODE_STEP={step + 1} RPC=START "
                f"input={'prompt' if step == 0 else 'cached-session'}",
                flush=True,
            )
            step_start = time.perf_counter()
            with torch.inference_mode():
                step_output = model.generate(
                    step_input,
                    max_new_tokens=1,
                    do_sample=False,
                    use_cache=True,
                    session=session,
                )
            # The first generate() call returns prompt + first token;
            # resumed calls return only the newly generated token.
            if step_output.ndim != 2 or step_output.shape[0] != 1 or step_output.shape[1] < 1:
                raise RuntimeError(
                    f"Decode step {step + 1} returned unexpected shape {tuple(step_output.shape)}"
                )
            next_token = step_output[:, -1:]
            generated_ids = torch.cat((generated_ids, next_token), dim=1)
            token_id = int(next_token.item())
            step_elapsed = time.perf_counter() - step_start
            decode_step_seconds.append(step_elapsed)
            if first_token_seconds is None:
                first_token_seconds = time.perf_counter() - generation_start
            print(
                f"KV_DECODE_STEP={step + 1} RPC=PASS token_id={token_id} "
                f"session_position={session.position} seconds={step_elapsed:.6f}",
                flush=True,
            )
            if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
                print("KV_DECODE_STOP=EOS", flush=True)
                break

    generation_elapsed = time.perf_counter() - generation_start
    new_tokens = generated_ids[0, input_ids.shape[1]:]
    if new_tokens.numel() == 0:
        raise RuntimeError("Greedy decode returned no new tokens")
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"TOKEN_GENERATION=PASS new_tokens={new_tokens.numel()}", flush=True)
    print(f"GENERATED_TEXT={generated_text!r}", flush=True)
    measured_tokens = int(new_tokens.numel())
    tokens_per_second = measured_tokens / generation_elapsed if generation_elapsed > 0 else 0.0
    decode_only = decode_step_seconds[1:]
    decode_tokens_per_second = (
        len(decode_only) / sum(decode_only) if decode_only and sum(decode_only) > 0 else None
    )
    print(f"GENERATION_SECONDS={generation_elapsed:.6f}", flush=True)
    print(f"TIME_TO_FIRST_TOKEN_SECONDS={first_token_seconds:.6f}", flush=True)
    print(f"END_TO_END_TOKENS_PER_SECOND={tokens_per_second:.6f}", flush=True)
    if decode_tokens_per_second is not None:
        print(f"DECODE_ONLY_TOKENS_PER_SECOND={decode_tokens_per_second:.6f}", flush=True)
    print("DECODE_STEP_SECONDS=" + json.dumps(decode_step_seconds), flush=True)

    metrics.update({
        "test": "distributed BLOOM causal-LM generation",
        "prompt": prompt,
        "generated_tokens": measured_tokens,
        "generated_text": generated_text,
        "generation_seconds": generation_elapsed,
        "time_to_first_token_seconds": first_token_seconds,
        "tokens_per_second_including_first_token": tokens_per_second,
        "decode_tokens_per_second_excluding_first_token": decode_tokens_per_second,
        "per_token_latency_seconds": decode_latencies,
        "decode_latency_median_seconds": statistics.median(decode_latencies) if decode_latencies else None,
        "decode_latency_min_seconds": min(decode_latencies) if decode_latencies else None,
        "decode_latency_max_seconds": max(decode_latencies) if decode_latencies else None,
        "time_to_first_token_seconds": first_token_seconds,
        "end_to_end_tokens_per_second": tokens_per_second,
        "decode_step_seconds": decode_step_seconds,
        "decode_only_tokens_per_second": decode_tokens_per_second,
        "measurement_note": "Single short run; includes first-token/prefill overhead in end-to-end rate. Decode-only rate excludes first step and is reported only when at least two tokens are generated.",
    })
    Path("petals_distributed_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    try:
        manager.shutdown()
    except Exception:
        pass
    try:
        manager.dht.shutdown()
        manager.dht.join()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
