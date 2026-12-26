#!/usr/bin/env python3
"""Generate with the original Petals client over MatrixFlow's IPFS-bootstrap bridge."""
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
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "8"))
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

    messages = [{"role": "user", "content": "In one concise sentence, explain what a distributed computer does."}]
    if getattr(tokenizer, "chat_template", None):
        input_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        inputs = {"input_ids": input_ids}
        prompt = messages[0]["content"]
    else:
        prompt = messages[0]["content"]
        inputs = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(inputs["input_ids"].shape[1])
    requested_new_tokens = 8

    print("PROMPT=" + prompt, flush=True)
    print("PROMPT_TOKENS=" + str(prompt_tokens), flush=True)
    print("REQUESTED_NEW_TOKENS=" + str(requested_new_tokens), flush=True)
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=requested_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    elapsed = time.perf_counter() - start

    generated_tokens = int(outputs.shape[1] - prompt_tokens)
    if generated_tokens <= 0:
        raise RuntimeError("Petals returned no generated tokens")
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    end_to_end_tps = generated_tokens / elapsed

    metrics = {
        "model": MODEL_NAME,
        "transport": "Hivemind DHT + IPFS-bootstrapped libp2p P2P",
        "dht_prefix": DHT_PREFIX,
        "workers": len(workers),
        "remote_blocks": EXPECTED_BLOCKS,
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "generation_seconds": elapsed,
        "end_to_end_tokens_per_second": end_to_end_tps,
        "torch_threads": 1,
        "generated_text": generated_text,
    }
    Path("petals_distributed_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    print("GENERATED_TEXT=" + generated_text, flush=True)
    print(f"GENERATION_SECONDS={elapsed:.6f}", flush=True)
    print(f"GENERATED_TOKENS={generated_tokens}", flush=True)
    print(f"END_TO_END_TOKENS_PER_SECOND={end_to_end_tps:.6f}", flush=True)
    print("DISTRIBUTED_PETALS_INFERENCE=PASS", flush=True)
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
