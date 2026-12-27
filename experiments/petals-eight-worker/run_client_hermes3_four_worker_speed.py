#!/usr/bin/env python3
"""Run a Hermes 3 function-call generation test through a private Petals swarm.

The generated tool call is parsed and validated only. This script never executes
an external function or performs a real cluster-management action.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ipfs_hivemind_patch import MatrixFlowIPFSDHT
from hivemind.p2p import P2P
from hivemind.proto import runtime_pb2

# Keep Petals' original model and RPC implementation; replace only its
# Hivemind DHT transport constructor with the MatrixFlow relay bridge.
import petals.client.routing.sequence_manager as sequence_manager_module
sequence_manager_module.DHT = MatrixFlowIPFSDHT

# Trace the actual libp2p inference stream boundaries, not just Petals' input
# queue. This distinguishes stream-open, request-write, and response-read
# failures for each remote block group.
_original_call_binary_stream_handler = P2P.call_binary_stream_handler

async def _matrixflow_trace_call_binary_stream_handler(self, peer_id, handler_name):
    if not str(handler_name).endswith(".rpc_inference"):
        return await _original_call_binary_stream_handler(self, peer_id, handler_name)
    print(
        f"MFC_CLIENT_P2P_STREAM_OPEN=START handler={handler_name} peer={peer_id}",
        flush=True,
    )
    try:
        result = await _original_call_binary_stream_handler(self, peer_id, handler_name)
    except Exception as exc:
        print(
            f"MFC_CLIENT_P2P_STREAM_OPEN=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    print(
        f"MFC_CLIENT_P2P_STREAM_OPEN=PASS handler={handler_name} stream={result[0]!r}",
        flush=True,
    )
    return result

P2P.call_binary_stream_handler = _matrixflow_trace_call_binary_stream_handler

_original_send_protobuf = P2P.send_protobuf

async def _matrixflow_trace_send_protobuf(protobuf, writer):
    if not isinstance(protobuf, runtime_pb2.ExpertRequest):
        return await _original_send_protobuf(protobuf, writer)
    print(
        f"MFC_CLIENT_P2P_STREAM_SEND=START uid={protobuf.uid!r} "
        f"tensors={len(protobuf.tensors)} metadata_bytes={len(protobuf.metadata)} "
        f"serialized_bytes={len(protobuf.SerializeToString())}",
        flush=True,
    )
    try:
        result = await _original_send_protobuf(protobuf, writer)
    except BaseException as exc:
        print(
            f"MFC_CLIENT_P2P_STREAM_SEND=TERMINATED type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    print("MFC_CLIENT_P2P_STREAM_SEND=PASS", flush=True)
    return result

P2P.send_protobuf = staticmethod(_matrixflow_trace_send_protobuf)

_original_receive_protobuf = P2P.receive_protobuf

async def _matrixflow_trace_receive_protobuf(input_protobuf_type, reader):
    if input_protobuf_type is not runtime_pb2.ExpertResponse:
        return await _original_receive_protobuf(input_protobuf_type, reader)
    print("MFC_CLIENT_P2P_STREAM_RECEIVE=WAIT", flush=True)
    try:
        response, error = await _original_receive_protobuf(input_protobuf_type, reader)
    except Exception as exc:
        print(
            f"MFC_CLIENT_P2P_STREAM_RECEIVE=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    if error is not None:
        print(
            f"MFC_CLIENT_P2P_STREAM_RECEIVE=RPC_ERROR message={error.message}",
            flush=True,
        )
    else:
        print(
            f"MFC_CLIENT_P2P_STREAM_RECEIVE=PASS tensors={len(response.tensors)}",
            flush=True,
        )
    return response, error

P2P.receive_protobuf = staticmethod(_matrixflow_trace_receive_protobuf)
print("MFC_CLIENT_P2P_STREAM_TRACE=INSTALLED", flush=True)

from petals import AutoDistributedModelForCausalLM
from petals.client.inference_session import _ServerInferenceSession


MODEL_NAME = os.environ.get("MODEL_NAME", "NousResearch/Hermes-3-Llama-3.2-3B")
_ACTIVE_MANAGER = None
DHT_PREFIX = os.environ["MF_DHT_PREFIX"]
BOOTSTRAP = (
    "/dns/bootstrap1.petals.dev/tcp/31337/p2p/"
    "QmedTaZXmULqwspJXz44SsPZyTNKxhnnFvYRajfH7MGhCY"
)
EXPECTED_BLOCKS = int(os.environ.get("MF_EXPECTED_BLOCKS", "28"))
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "7"))
ROUTE_TIMEOUT = int(os.environ.get("MF_ROUTE_TIMEOUT", "600"))
REQUEST_TIMEOUT = int(os.environ.get("MF_REQUEST_TIMEOUT", "120"))
MAX_RETRIES = int(os.environ.get("MF_MAX_RETRIES", "1"))


async def _matrixflow_trace_inference_inputs(queue, input_timeout=None):
    """Trace queue messages as they enter Petals' persistent P2P inference stream."""
    sequence = 0
    while True:
        print(f"MFC_CLIENT_STREAM_WAIT sequence={sequence + 1}", flush=True)
        try:
            request = await asyncio.wait_for(queue.get(), input_timeout)
        except BaseException as exc:
            print(
                f"MFC_CLIENT_STREAM_WAIT=TERMINATED type={type(exc).__name__} "
                f"message={exc}",
                flush=True,
            )
            raise
        sequence += 1
        print(
            f"MFC_CLIENT_STREAM_YIELD sequence={sequence} uid={request.uid!r} "
            f"tensors={len(request.tensors)} metadata_bytes={len(request.metadata)}",
            flush=True,
        )
        yield request
        if not request.uid and not request.tensors:
            print("MFC_CLIENT_STREAM_END=PASS", flush=True)
            break


# This only observes Petals' existing queue-to-stream adapter; it does not
# replace InferenceSession or the underlying RPC implementation.
_ServerInferenceSession._read_inputs_from_queue = staticmethod(
    _matrixflow_trace_inference_inputs
)
print("MFC_CLIENT_STREAM_DIAGNOSTICS=INSTALLED", flush=True)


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
                    "peer_id": peer_id,
                    "blocks": [],
                },
            )
            entry["blocks"].append(block_index)
            online_here.append(peer_key)
        if not online_here:
            missing_blocks.append(block_index)
    return len(block_infos), missing_blocks, workers


def make_tool_prompt(tokenizer):
    tool_spec = {
        "type": "function",
        "function": {
            "name": "get_cluster_status",
            "description": "Return the current status of a distributed compute cluster.",
            "parameters": {
                "type": "object",
                "properties": {"cluster": {"type": "string"}},
                "required": ["cluster"],
            },
        },
    }
    function_call_schema = {
        "properties": {
            "arguments": {"title": "Arguments", "type": "object"},
            "name": {"title": "Name", "type": "string"},
        },
        "required": ["arguments", "name"],
        "title": "FunctionCall",
        "type": "object",
    }
    system_prompt = (
        "You are a function calling AI model. You are provided with function signatures within "
        "<tools></tools> XML tags. You may call one or more functions to assist with the user query. "
        "Do not make assumptions about what values to plug into functions. Available tools: "
        "<tools> " + json.dumps(tool_spec, separators=(",", ":")) + " </tools> "
        "Use this JSON schema for each call: " + json.dumps(function_call_schema, separators=(",", ":")) + " "
        "Return each function call as a JSON object with name and arguments inside <tool_call></tool_call> tags. "
        "Example: <tool_call>{\"arguments\":{\"cluster\":\"alpha\"},"
        "\"name\":\"get_cluster_status\"}</tool_call>"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Check the MatrixFlow cluster status for cluster alpha."},
    ]
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError("Hermes tokenizer has no chat_template; refusing an unformatted tool-call test")
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    return messages, input_ids


def parse_tool_call(generated_text: str):
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", generated_text, re.DOTALL)
    if not match:
        # Some decoders may stop after the JSON body without emitting the closing tag.
        match = re.search(r"<tool_call>\s*(\{.*\})", generated_text, re.DOTALL)
    if not match:
        return None
    decoder = json.JSONDecoder()
    payload, _end = decoder.raw_decode(match.group(1).strip())
    return payload


def main() -> int:
    global _ACTIVE_MANAGER
    torch_threads = max(1, int(os.environ.get("MFC_TORCH_THREADS", "4")))
    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)
    try:
        cpu_affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_affinity = "unknown"
    print(
        f"MFC_CLIENT_CPU_CONFIG=torch_threads={torch.get_num_threads()} "
        f"interop_threads=1 cpu_count={os.cpu_count()} affinity={cpu_affinity}",
        flush=True,
    )

    print("MODEL=" + MODEL_NAME, flush=True)
    print("DHT_PREFIX=" + DHT_PREFIX, flush=True)
    print("TOOL_CALL_TEST=STRUCTURED_OUTPUT_ONLY", flush=True)

    print("TOKENIZER_LOAD=START", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("TOKENIZER_LOAD=PASS", flush=True)
    print("TOKENIZER_CHAT_TEMPLATE=" + str(bool(getattr(tokenizer, "chat_template", None))), flush=True)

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
    _ACTIVE_MANAGER = manager
    manager.config.request_timeout = REQUEST_TIMEOUT
    manager.config.max_retries = MAX_RETRIES
    manager.config.ping_timeout = 5
    print("ROUTE_MANAGER_CREATED=PASS", flush=True)
    print(
        f"PETALS_RPC_LIMITS request_timeout={REQUEST_TIMEOUT}s "
        f"max_retries={MAX_RETRIES} ping_timeout=5s",
        flush=True,
    )
    effective_prefix = manager.config.dht_prefix
    print("CLIENT_EFFECTIVE_DHT_PREFIX=" + str(effective_prefix), flush=True)
    if effective_prefix != DHT_PREFIX:
        raise RuntimeError(
            f"Client DHT prefix mismatch: config={effective_prefix!r}, "
            f"workflow={DHT_PREFIX!r}"
        )
    block_uids = manager.state.sequence_info.block_uids
    if len(block_uids) != EXPECTED_BLOCKS or not all(
        uid.startswith(DHT_PREFIX) for uid in block_uids
    ):
        raise RuntimeError(
            f"Client block UIDs do not use expected DHT prefix {DHT_PREFIX!r}"
        )
    print("CLIENT_BLOCK_UID_PREFIX=PASS", flush=True)
    if not manager._thread.is_alive():
        manager._thread.start()
    if not manager._thread.is_alive():
        raise RuntimeError("Petals route-manager update thread failed to start")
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
        if block_count == EXPECTED_BLOCKS and not missing and len(workers) == EXPECTED_WORKERS:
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

    messages, input_ids = make_tool_prompt(tokenizer)
    full_tool_prompt_tokens = int(input_ids.shape[1])
    diagnostic_prompt_limit = int(os.environ.get("MF_DIAGNOSTIC_PROMPT_TOKENS", "0"))
    prefill_chunk_tokens = int(os.environ.get("MF_PREFILL_CHUNK_TOKENS", "0"))
    # Chunked prefill is a normal inference optimization, not diagnostic
    # prompt truncation. Only a positive explicit token limit enables the
    # diagnostic path; zero means retain the complete Hermes tool prompt.
    diagnostic_mode = diagnostic_prompt_limit > 0
    if prefill_chunk_tokens < 0:
        raise ValueError("MF_PREFILL_CHUNK_TOKENS cannot be negative")
    if diagnostic_mode:
        if diagnostic_prompt_limit > full_tool_prompt_tokens:
            raise ValueError(
                f"Diagnostic prompt limit {diagnostic_prompt_limit} exceeds "
                f"the actual tool prompt length {full_tool_prompt_tokens}"
            )
        input_ids = input_ids[:, :diagnostic_prompt_limit].contiguous()
        print(
            f"DIAGNOSTIC_PROMPT_TRUNCATION=ON full_tokens={full_tool_prompt_tokens} "
            f"used_tokens={diagnostic_prompt_limit}",
            flush=True,
        )
    else:
        print(
            f"DIAGNOSTIC_PROMPT_TRUNCATION=OFF full_tokens={full_tool_prompt_tokens}",
            flush=True,
        )
    prompt_tokens = int(input_ids.shape[1])
    if prompt_tokens < 1:
        raise RuntimeError("Prompt selection produced zero input tokens")
    print("TOOL_PROMPT_TOKENS=" + str(prompt_tokens), flush=True)
    print("TOOL_NAME_EXPECTED=get_cluster_status", flush=True)
    print("TOOL_ARGUMENT_CLUSTER_EXPECTED=alpha", flush=True)

    # First exercise ordinary distributed Llama forward (unary remote RPC)
    # with one real tokenizer token. If this passes but the following
    # InferenceSession stream fails, model weights/routes are usable and the
    # failure is isolated to the streaming KV-cache RPC path.
    print("DIRECT_RPC_TEST=START input_tokens=1", flush=True)
    direct_rpc_start = time.perf_counter()
    with torch.inference_mode():
        direct_rpc_output = model(input_ids[:, :1], return_dict=True)
    direct_rpc_elapsed = time.perf_counter() - direct_rpc_start
    direct_logits = getattr(direct_rpc_output, "logits", None)
    if not isinstance(direct_logits, torch.Tensor):
        raise RuntimeError(
            "Direct distributed forward did not return a logits tensor: "
            + repr(type(direct_logits))
        )
    if direct_logits.ndim != 3 or direct_logits.shape[0] != 1 or direct_logits.shape[1] != 1:
        raise RuntimeError(f"Unexpected direct-forward logits shape: {tuple(direct_logits.shape)}")
    if not torch.isfinite(direct_logits).all():
        raise RuntimeError("Direct distributed forward returned NaN or Inf logits")
    print(
        f"DIRECT_RPC_TEST=PASS logits_shape={tuple(direct_logits.shape)} "
        f"seconds={direct_rpc_elapsed:.6f}",
        flush=True,
    )

    # Exercise the same bidirectional libp2p stream with increasing raw payloads.
    # A raw echo larger than the model activation separates transport backpressure
    # from Petals ExpertRequest protobuf / KV-cache handling.
    from hivemind.moe.client.remote_expert_worker import RemoteExpertWorker
    from hivemind.p2p import P2P

    stream_chunk_bytes = int(os.environ.get("MF_STREAM_CHUNK_BYTES", "16384"))
    if stream_chunk_bytes < 1024:
        raise ValueError("MF_STREAM_CHUNK_BYTES must be at least 1024")

    async def _matrixflow_chunked_send_raw_data(data, writer, *, chunk_size=stream_chunk_bytes):
        writer.write(len(data).to_bytes(P2P.HEADER_LEN, P2P.BYTEORDER))
        await asyncio.wait_for(writer.drain(), timeout=60)
        view = memoryview(data)
        for offset in range(0, len(view), chunk_size):
            writer.write(view[offset:offset + chunk_size])
            await asyncio.wait_for(writer.drain(), timeout=60)

    P2P.send_raw_data = staticmethod(_matrixflow_chunked_send_raw_data)
    print(
        f"MFC_P2P_CHUNKED_SEND=ENABLED chunk_bytes={stream_chunk_bytes} "
        "drain_after_each_chunk=True",
        flush=True,
    )

    raw_echo_results = []

    async def _run_raw_echo_size_probes():
        p2p = manager.state.p2p
        ordered_workers = sorted(
            workers.values(),
            key=lambda entry: min(entry["blocks"]) if entry["blocks"] else 10**9,
        )
        if not ordered_workers:
            raise RuntimeError("No online worker peers available for raw stream probe")
        target_worker = ordered_workers[0]
        peer_id = target_worker["peer_id"]
        print(
            f"MFC_RAW_ECHO_TARGET=START worker={target_worker['name']} peer={peer_id}",
            flush=True,
        )
        for payload_size in (64 * 1024, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024):
            writer = None
            started = time.perf_counter()
            try:
                _stream_info, reader, writer = await p2p.call_binary_stream_handler(
                    peer_id, "MatrixFlowStreamProbe.echo"
                )
                pattern = bytes(range(256))
                payload = (pattern * ((payload_size + 255) // 256))[:payload_size]
                expected_sha = hashlib.sha256(payload).hexdigest()
                writer.write(payload_size.to_bytes(8, "big"))
                await asyncio.wait_for(writer.drain(), timeout=60)
                for offset in range(0, len(payload), stream_chunk_bytes):
                    writer.write(payload[offset:offset + stream_chunk_bytes])
                    await asyncio.wait_for(writer.drain(), timeout=60)
                response_length = int.from_bytes(
                    await asyncio.wait_for(reader.readexactly(8), timeout=60),
                    "big",
                )
                if response_length != payload_size:
                    raise RuntimeError(
                        f"Raw echo length mismatch: expected={payload_size}, got={response_length}"
                    )
                response = await asyncio.wait_for(
                    reader.readexactly(response_length), timeout=90
                )
                actual_sha = hashlib.sha256(response).hexdigest()
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"Raw echo SHA-256 mismatch: expected={expected_sha}, got={actual_sha}"
                    )
                elapsed = time.perf_counter() - started
                raw_echo_results.append({
                    "worker": target_worker["name"],
                    "bytes": payload_size,
                    "sha256": actual_sha,
                    "seconds": elapsed,
                    "ok": True,
                })
                print(
                    f"MFC_RAW_ECHO_SIZE_PROBE=PASS worker={target_worker['name']} "
                    f"bytes={payload_size} sha256={actual_sha} seconds={elapsed:.6f}",
                    flush=True,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - started
                raw_echo_results.append({
                    "worker": target_worker["name"],
                    "bytes": payload_size,
                    "seconds": elapsed,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(
                    f"MFC_RAW_ECHO_SIZE_PROBE=FAIL worker={target_worker['name']} "
                    f"bytes={payload_size} type={type(exc).__name__} message={exc}",
                    flush=True,
                )
            finally:
                if writer is not None:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except Exception:
                        pass

    skip_raw_echo_probes = os.environ.get("MF_SKIP_RAW_ECHO_PROBES", "0").strip().lower() in {"1", "true", "yes"}
    if skip_raw_echo_probes:
        print(
            "MFC_RAW_ECHO_SIZE_PROBE=SKIPPED reason=preserve_relay_connection_budget",
            flush=True,
        )
    else:
        print(
            "MFC_RAW_ECHO_SIZE_PROBE=START sizes=65536,262144,1048576,4194304 "
            f"chunk_bytes={stream_chunk_bytes}",
            flush=True,
        )
        RemoteExpertWorker.run_coroutine(_run_raw_echo_size_probes())
        print(
            "MFC_RAW_ECHO_SIZE_PROBE=SUMMARY "
            f"passed={sum(1 for item in raw_echo_results if item['ok'])}/"
            f"{len(raw_echo_results)}",
            flush=True,
        )

    max_new_tokens = int(os.environ.get("MF_GENERATION_TOKENS", "64"))
    if max_new_tokens < 1:
        raise ValueError("MF_GENERATION_TOKENS must be at least 1")
    worker_max_length = int(os.environ.get("MF_WORKER_MAX_LENGTH", "256"))
    if prompt_tokens + max_new_tokens > worker_max_length:
        max_new_tokens = worker_max_length - prompt_tokens
        print(
            f"GENERATION_BUDGET=CLAMPED tokens={max_new_tokens} "
            f"worker_max_length={worker_max_length}",
            flush=True,
        )
    if max_new_tokens < 1:
        raise RuntimeError(
            f"Tool prompt ({prompt_tokens} tokens) fills the {worker_max_length}-token worker limit"
        )

    if prefill_chunk_tokens == 0:
        prefill_chunk_tokens = prompt_tokens
    if prefill_chunk_tokens > prompt_tokens:
        raise ValueError(
            f"MF_PREFILL_CHUNK_TOKENS={prefill_chunk_tokens} exceeds prompt length {prompt_tokens}"
        )
    prefill_chunk_count = (prompt_tokens + prefill_chunk_tokens - 1) // prefill_chunk_tokens
    session_max_length = prompt_tokens + max_new_tokens
    generated_token_parts = []
    print(
        f"KV_SESSION=START max_length={session_max_length} "
        f"prompt_tokens={prompt_tokens} max_new_tokens={max_new_tokens} "
        f"prefill_chunk_tokens={prefill_chunk_tokens} "
        f"prefill_chunks={prefill_chunk_count}",
        flush=True,
    )
    start = time.perf_counter()
    prefill_started = time.perf_counter()
    with model.inference_session(max_length=session_max_length) as session:
        logits = None
        with torch.inference_mode():
            # Preserve the prompt in order, but keep each activation tensor small.
            # The InferenceSession retains per-worker KV state between these forwards.
            for chunk_index, offset in enumerate(
                range(0, prompt_tokens, prefill_chunk_tokens),
                start=1,
            ):
                prompt_chunk = input_ids[:, offset:offset + prefill_chunk_tokens]
                chunk_output = model(
                    input_ids=prompt_chunk,
                    use_cache=True,
                    return_dict=True,
                )
                logits = chunk_output.logits
                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.ndim != 3
                    or logits.shape[0] != 1
                    or logits.shape[1] != prompt_chunk.shape[1]
                    or not torch.isfinite(logits[:, -1, :]).all().item()
                ):
                    raise RuntimeError(
                        f"Prefill chunk {chunk_index} returned invalid logits: "
                        f"{getattr(logits, 'shape', None)}"
                    )
                print(
                    f"KV_PREFILL_CHUNK={chunk_index}/{prefill_chunk_count} PASS "
                    f"tokens={offset + 1}-{offset + prompt_chunk.shape[1]} "
                    f"session_position={session.position}",
                    flush=True,
                )
        if logits is None:
            raise RuntimeError("No prompt prefill chunks were processed")
        prefill_seconds = time.perf_counter() - prefill_started
        decode_started = time.perf_counter()

        for step in range(max_new_tokens):
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated_token_parts.append(next_token)
            token_id = int(next_token.item())
            print(
                f"KV_DECODE_STEP={step + 1} RPC=PASS token_id={token_id} "
                f"session_position={session.position}",
                flush=True,
            )
            if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
                print("KV_DECODE_STOP=EOS", flush=True)
                break
            if step + 1 < max_new_tokens:
                with torch.inference_mode():
                    decode_output = model(
                        input_ids=next_token,
                        use_cache=True,
                        return_dict=True,
                    )
                logits = decode_output.logits
                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.ndim != 3
                    or logits.shape[0] != 1
                    or logits.shape[1] != 1
                    or not torch.isfinite(logits[:, -1, :]).all().item()
                ):
                    raise RuntimeError(
                        f"Cached decode {step + 2} returned invalid logits: "
                        f"{getattr(logits, 'shape', None)}"
                    )
    decode_seconds = time.perf_counter() - decode_started
    elapsed = time.perf_counter() - start

    generated_token_ids = torch.cat(generated_token_parts, dim=1)[0]
    generated_tokens = int(generated_token_ids.numel())
    generated_text = tokenizer.decode(
        generated_token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    tool_call = parse_tool_call(generated_text)
    tool_call_valid = (
        isinstance(tool_call, dict)
        and tool_call.get("name") == "get_cluster_status"
        and isinstance(tool_call.get("arguments"), dict)
        and tool_call["arguments"].get("cluster") == "alpha"
    )
    generation_only_mode = (
        os.environ.get("MF_SKIP_TOOL_VALIDATION", "0").strip().lower()
        in {"1", "true", "yes"}
    )
    generation_succeeded = (
        generated_tokens >= 1
        if diagnostic_mode or generation_only_mode
        else tool_call_valid
    )

    metrics = {
        "model": MODEL_NAME,
        "transport": "Hivemind DHT + MatrixFlow static relay peers",
        "dht_prefix": DHT_PREFIX,
        "workers": len(workers),
        "remote_blocks": EXPECTED_BLOCKS,
        "prompt_tokens": prompt_tokens,
        "full_tool_prompt_tokens": full_tool_prompt_tokens,
        "diagnostic_mode": diagnostic_mode,
        "prefill_chunk_tokens": prefill_chunk_tokens,
        "prefill_chunk_count": prefill_chunk_count,
        "p2p_send_chunk_bytes": stream_chunk_bytes,
        "raw_echo_results": raw_echo_results,
        "raw_echo_probes_skipped": skip_raw_echo_probes,
        "generated_tokens": generated_tokens,
        "generation_seconds": elapsed,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "decode_tokens_per_second": generated_tokens / decode_seconds if decode_seconds > 0 else None,
        "session_max_length": session_max_length,
        "request_timeout_seconds": REQUEST_TIMEOUT,
        "max_retries": MAX_RETRIES,
        "end_to_end_tokens_per_second": generated_tokens / elapsed if elapsed > 0 else None,
        "generated_text": generated_text,
        "parsed_tool_call": tool_call,
        "tool_call_valid": tool_call_valid,
        "generation_only_mode": generation_only_mode,
        "tool_executed": False,
    }
    Path("petals_hermes3_tool_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print("GENERATED_TEXT=" + generated_text, flush=True)
    print("PARSED_TOOL_CALL=" + json.dumps(tool_call, sort_keys=True), flush=True)
    print("TOOL_CALL_VALID=" + str(tool_call_valid), flush=True)
    print("GENERATED_TOKENS=" + str(generated_tokens), flush=True)
    print(f"PREFILL_SECONDS={prefill_seconds:.6f}", flush=True)
    print(f"DECODE_SECONDS={decode_seconds:.6f}", flush=True)
    print(f"DECODE_TOKENS_PER_SECOND={generated_tokens / decode_seconds:.6f}", flush=True)
    print(f"GENERATION_SECONDS={elapsed:.6f}", flush=True)
    print(f"END_TO_END_TOKENS_PER_SECOND={generated_tokens / elapsed:.6f}", flush=True)
    print("TOOL_CALL_EXECUTED=False", flush=True)
    if diagnostic_mode:
        print("HERMES_TOOL_CALL_FORMAT=SKIPPED_DIAGNOSTIC_MODE", flush=True)
    elif generation_only_mode:
        print("HERMES_TOOL_CALL_FORMAT=SKIPPED_GENERATION_ONLY", flush=True)

    if not generation_succeeded:
        print("HERMES_TOOL_CALL_FORMAT=FAIL", flush=True)
        raise RuntimeError("Hermes did not emit the expected get_cluster_status tool call")
    if diagnostic_mode:
        print("DISTRIBUTED_PETALS_STREAM_PROBE=PASS", flush=True)
    elif generation_only_mode:
        print("DISTRIBUTED_PETALS_GENERATION_ONLY=PASS", flush=True)
    else:
        print("HERMES_TOOL_CALL_FORMAT=PASS", flush=True)
        print("DISTRIBUTED_PETALS_INFERENCE=PASS", flush=True)
    return 0


def _shutdown_active_manager() -> None:
    """Always release the Petals route manager and DHT, including on RPC errors."""
    manager = _ACTIVE_MANAGER
    if manager is None:
        return

    print("MFC_CLIENT_SHUTDOWN=START", flush=True)
    try:
        manager.shutdown()
        print("MFC_ROUTE_MANAGER_SHUTDOWN=PASS", flush=True)
    except Exception as exc:
        print(
            f"MFC_ROUTE_MANAGER_SHUTDOWN=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )

    try:
        manager.dht.shutdown()
        manager.dht.join()
        print("MFC_DHT_SHUTDOWN=PASS", flush=True)
    except Exception as exc:
        print(
            f"MFC_DHT_SHUTDOWN=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )
    print("MFC_CLIENT_SHUTDOWN=END", flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        _shutdown_active_manager()
