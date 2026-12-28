#!/usr/bin/env python3
"""Bounded model/KV/expert-cache capacity report; allocates metadata only."""
from __future__ import annotations
import argparse
import json
from moe_runtime import (CacheTier, ExpertShardMap, MIXTRAL_8X7B, OLMOE_1B_7B, PagedKVCache, QWEN3_30B_A3B_INSTRUCT_2507)


def gib(value: int) -> float:
    return round(value / 1024**3, 3)


def profile_report(profile, contexts: list[int]) -> dict:
    kv = {
        str(tokens): {
            "one_sequence_gib": gib(profile.kv_bytes_for_tokens(tokens)),
            "four_sequences_gib": gib(profile.kv_bytes_for_tokens(tokens, 4)),
        }
        for tokens in contexts
    }
    return {
        "model": profile.name,
        "layers": profile.layers,
        "experts": profile.experts,
        "top_k": profile.top_k,
        "weight_bits": profile.weight_bits,
        "kv_bytes_per_token_fp16": profile.kv_bytes_per_token,
        "kv_contexts": kv,
        "expert_bytes_per_layer_int4": profile.expert_bytes_per_layer,
        "active_experts_bytes_per_layer_int4": profile.active_expert_bytes_per_layer,
        "all_experts_all_layers_int4_gib": gib(profile.all_expert_bytes),
        "kv_precision_at_256k": {
            "fp16_gib": gib(profile.kv_bytes_for_tokens(262144)),
            "int8_estimate_gib": gib(profile.kv_bytes_for_tokens(262144) // 2),
            "fp4_estimate_gib": gib(profile.kv_bytes_for_tokens(262144) // 4),
        } if profile is QWEN3_30B_A3B_INSTRUCT_2507 else None,
    }


def simulate_mixtral_128k() -> dict:
    profile = MIXTRAL_8X7B
    cache = PagedKVCache(
        profile.kv_bytes_per_token, page_tokens=16,
        tier_capacities={
            CacheTier.LOCAL: 64 * 1024**2,
            CacheTier.HOST: 8 * 1024**3,
            CacheTier.NVME: 64 * 1024**3,
            CacheTier.REMOTE: 0,
        },
    )
    cache.create_sequence("mixtral-128k")
    cache.append("mixtral-128k", 131072)
    return cache.stats()


def simulate_qwen_256k() -> dict:
    profile = QWEN3_30B_A3B_INSTRUCT_2507
    cache = PagedKVCache(
        profile.kv_bytes_per_token, page_tokens=16,
        tier_capacities={
            CacheTier.LOCAL: 64 * 1024**2,
            CacheTier.HOST: 8 * 1024**3,
            CacheTier.NVME: 64 * 1024**3,
            CacheTier.REMOTE: 0,
        },
    )
    cache.create_sequence("qwen3-256k")
    cache.append("qwen3-256k", 262144)
    return cache.stats()


def simulate_qwen_distributed_dispatch() -> dict:
    logits = [
        [float((expert * 13 + token * 7) % 97) for expert in range(128)]
        for token in range(16)
    ]
    return ExpertShardMap(num_experts=128, workers=4).plan(
        logits, top_k=8, hidden_size=2048, activation_bytes=2
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", nargs="+", type=int, default=[8192, 32768, 131072, 262144])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    contexts = [min(v, 4096) for v in args.contexts] if args.smoke else args.contexts
    report = {
        "profiles": [
            profile_report(MIXTRAL_8X7B, contexts),
            profile_report(OLMOE_1B_7B, contexts),
            profile_report(QWEN3_30B_A3B_INSTRUCT_2507, contexts),
        ],
        "mixtral_128k_paged_cache": simulate_mixtral_128k(),
        "qwen3_256k_paged_cache": simulate_qwen_256k(),
        "qwen3_distributed_dispatch": simulate_qwen_distributed_dispatch(),
        "notes": [
            "KV payload is capacity-accounted, not allocated or read/written.",
            "FP16 KV is the baseline; INT8/FP4 KV needs separate accuracy validation.",
            "INT4 expert bytes exclude scales, metadata, alignment and runtime buffers.",
            "No full-model token-generation or speedup claim is made by this simulator.",
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
