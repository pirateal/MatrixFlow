#!/usr/bin/env python3
"""Generate with the original Petals client over MatrixFlow's IPFS-bootstrap bridge.

KV-cache diagnostics are emitted per prefill/decode RPC for fault isolation.
"""
from __future__ import annotations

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

    # Diagnose the causal-LM cache path explicitly instead of hiding all
    # prefill/decode calls inside GenerationMixin. Each decode RPC sends one
    # token, matching the worker's max_batch_size=1 limit.
    prompt = "The"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids[:, :1]
    generated_ids = input_ids.clone()
    print(
        f"KV_PREFILL=START prompt={prompt!r} input_shape={tuple(input_ids.shape)}",
        flush=True,
    )
    generation_start = time.perf_counter()
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, use_cache=True, return_dict=True)
    if outputs.logits.ndim != 3 or outputs.logits.shape[:2] != input_ids.shape:
        raise RuntimeError(f"Unexpected prefill logits shape: {tuple(outputs.logits.shape)}")
    past_key_values = outputs.past_key_values
    if past_key_values is None:
        raise RuntimeError("Causal-LM prefill returned no past_key_values")
    print(
        f"KV_PREFILL=PASS logits_shape={tuple(outputs.logits.shape)} "
        f"cache_layers={len(past_key_values)}",
        flush=True,
    )

    eos_token_id = tokenizer.eos_token_id
    for step in range(8):
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_ids = torch.cat((generated_ids, next_token), dim=1)
        token_id = int(next_token.item())
        print(f"KV_DECODE_STEP={step + 1} token_id={token_id} RPC=START", flush=True)
        if eos_token_id is not None and token_id == eos_token_id:
            print("KV_DECODE_STOP=EOS", flush=True)
            break
        with torch.inference_mode():
            outputs = model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
        if outputs.past_key_values is None:
            raise RuntimeError(f"Decode step {step + 1} returned no past_key_values")
        past_key_values = outputs.past_key_values
        print(
            f"KV_DECODE_STEP={step + 1} RPC=PASS "
            f"logits_shape={tuple(outputs.logits.shape)} "
            f"cache_layers={len(past_key_values)}",
            flush=True,
        )

    generation_elapsed = time.perf_counter() - generation_start
    new_tokens = generated_ids[0, input_ids.shape[1]:]
    if new_tokens.numel() == 0:
        raise RuntimeError("Greedy decode returned no new tokens")
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"TOKEN_GENERATION=PASS new_tokens={new_tokens.numel()}", flush=True)
    print(f"GENERATED_TEXT={generated_text!r}", flush=True)
    print(f"GENERATION_SECONDS={generation_elapsed:.6f}", flush=True)

    metrics.update({
        "test": "distributed BLOOM causal-LM generation",
        "prompt": prompt,
        "generated_tokens": int(new_tokens.numel()),
        "generated_text": generated_text,
        "generation_seconds": generation_elapsed,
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
