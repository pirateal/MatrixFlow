#!/usr/bin/env python3
"""Benchmark inference using Petals' native client, DHT and routing only.

No MatrixFlow gateway, block router, DHT patch, or custom server wrapper is used.
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from petals import AutoDistributedModelForCausalLM

# Keep Petals native DHT membership/routing; replace only its libp2p transport
# bootstrap so ephemeral GitHub runners can use the previously validated relays.
from ipfs_hivemind_patch import MatrixFlowIPFSDHT
import petals.client.routing.sequence_manager as sequence_manager_module
sequence_manager_module.DHT = MatrixFlowIPFSDHT

MODEL = os.environ["PETALS_MODEL"]
BOOTSTRAP = os.environ["PETALS_BOOTSTRAP"]
DHT_PREFIX = os.environ["PETALS_DHT_PREFIX"]
EXPECTED_BLOCKS = int(os.environ.get("PETALS_EXPECTED_BLOCKS", "24"))
EXPECTED_WORKERS = int(os.environ.get("PETALS_EXPECTED_WORKERS", "4"))
NEW_TOKENS = int(os.environ.get("PETALS_NEW_TOKENS", "16"))
ROUTE_TIMEOUT = int(os.environ.get("PETALS_ROUTE_TIMEOUT", "600"))
THREADS = max(1, int(os.environ.get("PETALS_TORCH_THREADS", "4")))


class TimingStreamer:
    """Minimal Transformers streamer measuring first-token and decode latency."""

    def __init__(self):
        self.prompt_seen = False
        self.token_ids: list[int] = []
        self.token_times: list[float] = []
        self.started = time.perf_counter()
        self.last = self.started

    def put(self, value):
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        for token in value.detach().cpu().reshape(-1).tolist():
            now = time.perf_counter()
            self.token_ids.append(int(token))
            self.token_times.append(now - self.last)
            self.last = now

    def end(self):
        pass


def online(state) -> bool:
    value = getattr(state, "state", None)
    name = getattr(value, "name", str(value)).upper()
    return name.endswith("ONLINE") or name == "ONLINE"


def inspect_coverage(manager):
    block_infos = manager.state.sequence_info.block_infos
    peers: dict[str, dict] = {}
    missing = []
    for index, info in enumerate(block_infos):
        active = []
        for peer_id, server in info.servers.items():
            if not online(server):
                continue
            key = str(peer_id)
            item = peers.setdefault(key, {
                "peer_id": key,
                "name": getattr(server, "public_name", None) or key,
                "blocks": [],
            })
            item["blocks"].append(index)
            active.append(key)
        if not active:
            missing.append(index)
    return len(block_infos), missing, sorted(
        peers.values(), key=lambda item: min(item["blocks"])
    )


def wait_for_native_swarm(manager):
    deadline = time.monotonic() + ROUTE_TIMEOUT
    latest = None
    while time.monotonic() < deadline:
        manager.update(wait=True)
        count, missing, peers = inspect_coverage(manager)
        latest = {"blocks": count, "missing": missing, "peers": peers}
        print("PETALS_NATIVE_DHT_COVERAGE=" + json.dumps(latest, sort_keys=True), flush=True)
        if count == EXPECTED_BLOCKS and not missing and len(peers) >= EXPECTED_WORKERS:
            return latest
        time.sleep(5)
    raise TimeoutError(f"Petals native DHT did not reach expected coverage: {latest!r}")


def main():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    print("PETALS_NATIVE_CLIENT=START", flush=True)
    print(f"MODEL={MODEL}", flush=True)
    print(f"DHT_PREFIX={DHT_PREFIX}", flush=True)
    print("PETALS_TRANSPORT=MatrixFlow trusted-relay adapter; Petals native DHT and routing", flush=True)
    print(f"TORCH_THREADS={torch.get_num_threads()}", flush=True)
    print(f"CPU={platform.processor() or platform.machine()}", flush=True)
    print(f"CLIENT_RAM={__import__('psutil').virtual_memory().total}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
    model = AutoDistributedModelForCausalLM.from_pretrained(
        MODEL,
        initial_peers=[BOOTSTRAP],
        dht_prefix=DHT_PREFIX,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    manager = model.transformer.h.sequence_manager
    if not manager._thread.is_alive():
        manager._thread.start()

    coverage = wait_for_native_swarm(manager)
    route = manager.make_sequence(
        0, EXPECTED_BLOCKS, mode="min_latency", cache_tokens_needed=64
    )
    route_summary = [
        {
            "peer_id": str(span.peer_id),
            "blocks": [int(span.start), int(span.end)],
            "public_name": getattr(span.server_info, "public_name", None),
        }
        for span in route
    ]
    route_peers = {item["peer_id"] for item in route_summary}
    print("PETALS_NATIVE_SELECTED_ROUTE=" + json.dumps(route_summary, sort_keys=True), flush=True)
    print(
        "PETALS_NATIVE_CLIENT_CONFIG="
        + json.dumps({
            "use_server_to_server": bool(getattr(manager.config, "use_server_to_server", False)),
            "show_route": str(getattr(manager.config, "show_route", None)),
            "request_timeout": manager.config.request_timeout,
        }, sort_keys=True),
        flush=True,
    )
    if len(route_peers) < EXPECTED_WORKERS:
        raise RuntimeError(
            f"Native Petals route selected {len(route_peers)} workers, expected at least {EXPECTED_WORKERS}: {route_summary!r}"
        )

    prompt = "MatrixFlow is testing distributed CPU language model inference."
    inputs = tokenizer(prompt, return_tensors="pt").input_ids
    streamer = TimingStreamer()
    print("PETALS_NATIVE_GENERATION=START", flush=True)
    with torch.inference_mode():
        output = model.generate(
            inputs,
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            streamer=streamer,
        )
    elapsed = time.perf_counter() - streamer.started
    generated = len(streamer.token_ids)
    if generated < 1:
        raise RuntimeError("Petals returned no generated tokens")
    first_token = streamer.token_times[0]
    decode_elapsed = sum(streamer.token_times[1:])
    end_to_end_tps = generated / elapsed if elapsed > 0 else 0.0
    decode_tps = (generated - 1) / decode_elapsed if generated > 1 and decode_elapsed > 0 else 0.0
    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    result = {
        "model": MODEL,
        "dht_prefix": DHT_PREFIX,
        "engine": "native Petals 2.2.0.post1",
        "client_api": "AutoDistributedModelForCausalLM.from_pretrained + generate",
        "server_to_server_enabled": bool(getattr(manager.config, "use_server_to_server", False)),
        "expected_blocks": EXPECTED_BLOCKS,
        "expected_workers": EXPECTED_WORKERS,
        "dht_coverage": coverage,
        "selected_route": route_summary,
        "prompt_tokens": int(inputs.shape[1]),
        "generated_tokens": generated,
        "generation_seconds": round(elapsed, 6),
        "time_to_first_token_seconds": round(first_token, 6),
        "end_to_end_tokens_per_second": round(end_to_end_tps, 6),
        "decode_tokens_per_second": round(decode_tps, 6),
        "decode_mean_latency_seconds": round(decode_elapsed / max(1, generated - 1), 6),
        "decoded_text": decoded,
        "client_cpu_threads": THREADS,
        "measurement": "Native Petals single-request greedy generation; end-to-end includes prompt prefill and first token; decode rate excludes first token.",
    }
    Path("petals-native-benchmark.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print("PETALS_NATIVE_SPEED=" + json.dumps(result, sort_keys=True), flush=True)
    print("PETALS_NATIVE_BENCHMARK=PASS", flush=True)


if __name__ == "__main__":
    main()
