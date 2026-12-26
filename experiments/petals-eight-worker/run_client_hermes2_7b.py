#!/usr/bin/env python3
"""Run Nous Hermes Llama-2 7B through eight MatrixFlow Petals CPU workers.

Validates all 32 remote blocks, a full remote hidden-state forward, cached
token-by-token generation, and an optional structured tool call. No tool is
executed by this diagnostic.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ipfs_hivemind_patch import MatrixFlowIPFSDHT

# Keep Petals' original model and RPC implementation; replace only the DHT
# constructor so the eight hosted workers use MatrixFlow's tested relay bridge.
import petals.client.routing.sequence_manager as sequence_manager_module
sequence_manager_module.DHT = MatrixFlowIPFSDHT

from petals import AutoDistributedModelForCausalLM
from petals.client.inference_session import _ServerInferenceSession


MODEL_NAME = os.environ.get("MODEL_NAME", "NousResearch/Nous-Hermes-llama-2-7b")
DHT_PREFIX = os.environ["MF_DHT_PREFIX"]
BOOTSTRAP = (
    "/dns/bootstrap1.petals.dev/tcp/31337/p2p/"
    "QmedTaZXmULqwspJXz44SsPZyTNKxhnnFvYRajfH7MGhCY"
)
EXPECTED_BLOCKS = int(os.environ.get("MF_EXPECTED_BLOCKS", "32"))
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "8"))
ROUTE_TIMEOUT = int(os.environ.get("MF_ROUTE_TIMEOUT", "1150"))
REQUEST_TIMEOUT = int(os.environ.get("MF_REQUEST_TIMEOUT", "150"))
MAX_RETRIES = int(os.environ.get("MF_MAX_RETRIES", "1"))
WORKER_MAX_LENGTH = int(os.environ.get("MF_WORKER_MAX_LENGTH", "256"))
MAX_NEW_TOKENS = int(os.environ.get("MF_GENERATION_TOKENS", "48"))


async def _trace_inference_inputs(queue, input_timeout=None):
    """Trace the exact requests yielded into each Petals inference stream."""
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


_ServerInferenceSession._read_inputs_from_queue = staticmethod(_trace_inference_inputs)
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
                    "blocks": [],
                },
            )
            entry["blocks"].append(block_index)
            online_here.append(peer_key)
        if not online_here:
            missing_blocks.append(block_index)
    return len(block_infos), missing_blocks, workers


def make_tool_prompt(tokenizer):
    # This checkpoint was fine-tuned using the Alpaca prompt format.
    prompt = (
        "### Instruction:\n"
        "You are a precise assistant that can call tools.\n"
        "The only available tool is get_cluster_status. Its arguments are an "
        "object with one required string field named cluster.\n"
        "For the user request below, call this tool. Return exactly one tool "
        "call in this format and do not add explanations:\n"
        '<tool_call>{"name":"get_cluster_status","arguments":{"cluster":"alpha"}}</tool_call>\n'
        "\n"
        "### Input:\n"
        "Check the MatrixFlow cluster status for cluster alpha.\n"
        "\n"
        "### Response:\n"
    )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    return prompt, encoded["input_ids"]


def parse_tool_call(generated_text: str):
    patterns = (
        r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
        r"<tool_call>\s*(\{.*\})",
    )
    for pattern in patterns:
        match = re.search(pattern, generated_text, re.DOTALL)
        if not match:
            continue
        try:
            return json.JSONDecoder().raw_decode(match.group(1).strip())[0]
        except json.JSONDecodeError:
            continue
    # Also accept a plain JSON object if the model omits the wrapper.
    match = re.search(r"(\{.*\})", generated_text, re.DOTALL)
    if match:
        try:
            return json.JSONDecoder().raw_decode(match.group(1).strip())[0]
        except json.JSONDecodeError:
            return None
    return None


def shutdown_manager(manager):
    try:
        manager.shutdown()
    except Exception as exc:
        print(f"CLIENT_MANAGER_SHUTDOWN_WARNING={type(exc).__name__}: {exc}", flush=True)
    try:
        manager.dht.shutdown()
        manager.dht.join()
    except Exception as exc:
        print(f"CLIENT_DHT_SHUTDOWN_WARNING={type(exc).__name__}: {exc}", flush=True)


def main() -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("MODEL=" + MODEL_NAME, flush=True)
    print("DHT_PREFIX=" + DHT_PREFIX, flush=True)
    print(f"EXPECTED_BLOCKS={EXPECTED_BLOCKS}", flush=True)
    print(f"EXPECTED_WORKERS={EXPECTED_WORKERS}", flush=True)
    print(f"WORKER_MAX_LENGTH={WORKER_MAX_LENGTH}", flush=True)

    print("TOKENIZER_LOAD=START", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    if getattr(tokenizer, "is_fast", False):
        raise RuntimeError("Expected the slow Llama tokenizer for this checkpoint")
    print("TOKENIZER_LOAD=PASS use_fast=False", flush=True)

    prompt, input_ids = make_tool_prompt(tokenizer)
    prompt_tokens = int(input_ids.shape[1])
    if prompt_tokens + MAX_NEW_TOKENS > WORKER_MAX_LENGTH:
        raise RuntimeError(
            f"tool prompt plus generation ({prompt_tokens}+{MAX_NEW_TOKENS}) "
            f"exceeds worker context {WORKER_MAX_LENGTH}"
        )
    print(f"TOOL_PROMPT_TOKENS={prompt_tokens}", flush=True)
    print("TOOL_CALL_EXPECTED=get_cluster_status(cluster=alpha)", flush=True)
    print("WORKER_PREFILL_CAPACITY=PASS", flush=True)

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
    manager.config.request_timeout = REQUEST_TIMEOUT
    manager.config.max_retries = MAX_RETRIES
    manager.config.ping_timeout = 5
    print(
        f"PETALS_RPC_LIMITS request_timeout={REQUEST_TIMEOUT}s "
        f"max_retries={MAX_RETRIES} ping_timeout=5s",
        flush=True,
    )
    effective_prefix = manager.config.dht_prefix
    print("CLIENT_EFFECTIVE_DHT_PREFIX=" + str(effective_prefix), flush=True)
    if effective_prefix != DHT_PREFIX:
        raise RuntimeError(
            f"DHT prefix mismatch: client={effective_prefix!r}, expected={DHT_PREFIX!r}"
        )
    block_uids = manager.state.sequence_info.block_uids
    if len(block_uids) != EXPECTED_BLOCKS or not all(
        uid.startswith(DHT_PREFIX) for uid in block_uids
    ):
        raise RuntimeError("client block UIDs do not match expected DHT prefix")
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
        block_count, missing, workers = last_snapshot or (
            0, list(range(EXPECTED_BLOCKS)), {}
        )
        raise RuntimeError(
            f"Expected {EXPECTED_BLOCKS} online blocks from {EXPECTED_WORKERS} workers; "
            f"found blocks={block_count}, missing={missing}, peers={len(workers)}"
        )

    print(f"REMOTE_BLOCK_COVERAGE={EXPECTED_BLOCKS}/{EXPECTED_BLOCKS}", flush=True)
    print(f"REMOTE_WORKER_COUNT={len(workers)}", flush=True)
    for peer_id, details in sorted(
        workers.items(),
        key=lambda item: min(item[1]["blocks"]) if item[1]["blocks"] else 999,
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

    # First test the complete remote transformer sequence with one hidden-state
    # position, separating all-block RPC correctness from text generation.
    hidden_size = int(model.config.hidden_size)
    torch.manual_seed(7)
    test_inputs = torch.randn(1, 1, hidden_size, dtype=torch.float32)
    print(
        f"DIRECT_RPC_TEST=START shape={tuple(test_inputs.shape)} "
        f"hidden_size={hidden_size}",
        flush=True,
    )
    rpc_start = time.perf_counter()
    with torch.inference_mode():
        rpc_outputs = model.transformer.h(test_inputs)
    rpc_elapsed = time.perf_counter() - rpc_start
    if (
        not isinstance(rpc_outputs, torch.Tensor)
        or tuple(rpc_outputs.shape) != tuple(test_inputs.shape)
    ):
        raise RuntimeError(
            f"remote forward shape mismatch: input={tuple(test_inputs.shape)} "
            f"output={getattr(rpc_outputs, 'shape', None)}"
        )
    if not torch.isfinite(rpc_outputs).all():
        raise RuntimeError("remote forward returned NaN or Inf values")
    print(f"DIRECT_RPC_TEST=PASS output_shape={tuple(rpc_outputs.shape)}", flush=True)
    print(f"DIRECT_RPC_SECONDS={rpc_elapsed:.6f}", flush=True)

    generated_ids = input_ids.clone()
    print(
        f"KV_SESSION=START max_length={prompt_tokens + MAX_NEW_TOKENS} "
        f"prompt_tokens={prompt_tokens} max_new_tokens={MAX_NEW_TOKENS}",
        flush=True,
    )
    generation_start = time.perf_counter()
    with model.inference_session(max_length=prompt_tokens + MAX_NEW_TOKENS) as session:
        for step in range(MAX_NEW_TOKENS):
            step_input = input_ids if step == 0 else None
            print(
                f"KV_DECODE_STEP={step + 1} RPC=START "
                f"input={'prefill' if step == 0 else 'cached-session'}",
                flush=True,
            )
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
                    f"decode step {step + 1} returned invalid shape "
                    f"{getattr(step_output, 'shape', None)}"
                )
            next_token = step_output[:, -1:]
            generated_ids = torch.cat((generated_ids, next_token), dim=1)
            token_id = int(next_token.item())
            token_text = tokenizer.decode(
                next_token[0],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            print(
                f"KV_DECODE_STEP={step + 1} RPC=PASS token_id={token_id} "
                f"token={token_text!r} session_position={session.position}",
                flush=True,
            )
            if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
                print("KV_DECODE_STOP=EOS", flush=True)
                break

    generation_elapsed = time.perf_counter() - generation_start
    generated_token_ids = generated_ids[0, prompt_tokens:]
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

    metrics = {
        "model": MODEL_NAME,
        "model_parameters": "7B",
        "model_architecture": "llama",
        "dht_prefix": DHT_PREFIX,
        "workers": len(workers),
        "remote_blocks": EXPECTED_BLOCKS,
        "worker_block_map": [
            {"name": item["name"], "blocks": sorted(item["blocks"])}
            for item in workers.values()
        ],
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "generation_seconds": generation_elapsed,
        "end_to_end_tokens_per_second": (
            generated_tokens / generation_elapsed if generation_elapsed > 0 else None
        ),
        "generated_text": generated_text,
        "parsed_tool_call": tool_call,
        "tool_call_valid": bool(tool_call_valid),
        "tool_executed": False,
        "direct_rpc_seconds": rpc_elapsed,
        "worker_max_length": WORKER_MAX_LENGTH,
        "worker_max_batch_tokens": WORKER_MAX_LENGTH,
    }
    Path("petals_hermes2_7b_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print("GENERATED_TEXT=" + generated_text, flush=True)
    print("PARSED_TOOL_CALL=" + json.dumps(tool_call, sort_keys=True), flush=True)
    print(f"GENERATED_TOKENS={generated_tokens}", flush=True)
    print(f"GENERATION_SECONDS={generation_elapsed:.6f}", flush=True)
    print(
        "END_TO_END_TOKENS_PER_SECOND="
        + f"{generated_tokens / generation_elapsed:.6f}",
        flush=True,
    )
    print("TOOL_CALL_EXECUTED=False", flush=True)
    if tool_call_valid:
        print("HERMES2_TOOL_CALL_FORMAT=PASS", flush=True)
    else:
        print("HERMES2_TOOL_CALL_FORMAT=NOT_ACHIEVED", flush=True)

    shutdown_manager(manager)
    if generated_tokens < 1:
        raise RuntimeError("distributed inference generated no tokens")
    print("DISTRIBUTED_PETALS_INFERENCE=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
