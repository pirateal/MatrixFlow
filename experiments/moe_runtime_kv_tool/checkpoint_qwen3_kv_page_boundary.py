#!/usr/bin/env python3
"""17-token Qwen3 layer-0 prompt prefill crossing a real KV payload page boundary.

Uses the pinned tokenizer and checkpoint weights, runs sequential causal GQA for
17 supplied prompt tokens, and writes each actual BF16 K/V pair into a bounded
file-backed payload cache with 16 token slots per page. This is one-layer CPU
validation, not full-model generation or an NVMe benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from checkpoint_metadata import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    CheckpointMetadataError,
    _config_dimensions,
    fetch_bytes,
    fetch_json,
)
from checkpoint_qwen3_layer0_forward import (
    fetch_checkpoint_tensor,
    fetch_embedding_row,
    rms_norm,
)
from checkpoint_sparse_layer_smoke import select_topk
from kv_payload_store import TieredPagedKVPayloadCache
from moe_runtime import CacheTier
from checkpoint_qwen3_two_token_decode import (
    apply_qwen3_rope,
    causal_gqa_decode_step,
)


def find_prompt_ids(tokenizer: Any, target_tokens: int = 16) -> tuple[str, list[int], str]:
    """Find natural text that the pinned tokenizer encodes to an exact token count."""
    patterns = (
        "Hello ",
        "Hello world ",
        "The quick brown fox ",
        "MatrixFlow ",
        "I am a test ",
        "one two three ",
        "The model runs ",
        "Hello world! ",
    )
    for pattern in patterns:
        for repeats in range(1, 65):
            text = pattern * repeats
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) == target_tokens:
                return text, [int(token_id) for token_id in ids], "pinned-tokenizer-exact-text"
    # Deterministic fallback: use one real token ID emitted by the pinned
    # tokenizer repeatedly. Report this as a token-ID sequence, not natural text.
    for candidate in ("Hello", "Hi", "world", "test", "1"):
        ids = tokenizer.encode(candidate, add_special_tokens=False).ids
        if len(ids) == 1:
            token_id = int(ids[0])
            return candidate, [token_id] * target_tokens, "repeated-single-token-id-fallback"
    raise CheckpointMetadataError("could not construct the requested tokenizer token sequence")


def run_page_boundary_prefill(
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    page_tokens: int = 16,
) -> dict[str, Any]:
    run_started = time.perf_counter()
    if page_tokens != 16:
        raise CheckpointMetadataError("this boundary experiment is fixed to 16 tokens/page")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    base = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    config = fetch_json(f"{base}/config.json")
    dims = _config_dimensions(config)
    if config.get("attention_bias", False):
        raise CheckpointMetadataError("attention bias path is not implemented")
    if config.get("rope_scaling") is not None:
        raise CheckpointMetadataError("only the checkpoint's default unscaled RoPE is supported")
    if config.get("decoder_sparse_step", 1) != 1:
        raise CheckpointMetadataError("layer 0 must be a sparse MoE layer")

    bos_token_id = config.get("bos_token_id")
    if bos_token_id is None:
        raise CheckpointMetadataError("checkpoint config has no BOS token ID")
    tokenizer_bytes = fetch_bytes(f"{base}/tokenizer.json", limit=64 * 1024 * 1024)
    try:
        tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8")).compile()
    except Exception as exc:
        raise CheckpointMetadataError(f"could not load pinned tokenizer.json: {exc}") from exc
    prompt_text, text_ids, prompt_mode = find_prompt_ids(tokenizer, target_tokens=page_tokens)
    input_ids = [int(bos_token_id), *text_ids]
    if len(input_ids) != page_tokens + 1:
        raise CheckpointMetadataError("expected exactly 17 prompt tokens including BOS")

    hidden = dims["hidden_size"]
    q_heads = dims["attention_heads"]
    kv_heads = dims["kv_heads"]
    head_dim = dims["head_dim"]
    experts = dims["experts"]
    top_k = dims["top_k"]
    vocab_size = int(config["vocab_size"])
    epsilon = float(config.get("rms_norm_eps", 1e-6))
    rope_theta = float(config.get("rope_theta", 10000.0))
    index = fetch_json(f"{base}/model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map")
    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
    selected_tensor_records: list[dict[str, Any]] = []

    # Fetch each distinct embedding row once; the prompt may reuse token IDs.
    embedding_by_id: dict[int, torch.Tensor] = {}
    for token_id in sorted(set(input_ids)):
        embedding, record = fetch_embedding_row(
            base_url=base,
            weight_map=weight_map,
            header_cache=header_cache,
            token_id=token_id,
            vocab_size=vocab_size,
            hidden_size=hidden,
        )
        embedding_by_id[token_id] = embedding
        selected_tensor_records.append(record)
    embedding_batch = torch.stack([embedding_by_id[token_id] for token_id in input_ids])

    tensor_specs = {
        "input_layernorm": ("model.layers.0.input_layernorm.weight", [hidden]),
        "q_proj": ("model.layers.0.self_attn.q_proj.weight", [q_heads * head_dim, hidden]),
        "k_proj": ("model.layers.0.self_attn.k_proj.weight", [kv_heads * head_dim, hidden]),
        "v_proj": ("model.layers.0.self_attn.v_proj.weight", [kv_heads * head_dim, hidden]),
        "o_proj": ("model.layers.0.self_attn.o_proj.weight", [hidden, q_heads * head_dim]),
        "q_norm": ("model.layers.0.self_attn.q_norm.weight", [head_dim]),
        "k_norm": ("model.layers.0.self_attn.k_norm.weight", [head_dim]),
        "post_attention_layernorm": ("model.layers.0.post_attention_layernorm.weight", [hidden]),
        "router": ("model.layers.0.mlp.gate.weight", [experts, hidden]),
    }
    tensors: dict[str, torch.Tensor] = {}
    for key, (name, shape) in tensor_specs.items():
        tensor, record = fetch_checkpoint_tensor(
            base_url=base,
            weight_map=weight_map,
            header_cache=header_cache,
            name=name,
            expected_shape=shape,
            max_bytes=32 * 1024 * 1024,
        )
        tensors[key] = tensor
        selected_tensor_records.append(record)

    model_tensor_fetch_seconds = time.perf_counter() - run_started
    kv_bytes_per_token = 2 * kv_heads * head_dim * 2
    key_steps: list[torch.Tensor] = []
    value_steps: list[torch.Tensor] = []
    cache_updates: list[dict[str, Any]] = []
    route_ids: list[list[int]] = []
    route_weights: list[list[float]] = []
    attention_sum_error_max = 0.0
    page_count_after_token_16 = None
    page_count_after_token_17 = None
    payload_hashes: list[str] = []
    expected_payloads: list[bytes] = []
    per_token_compute_seconds: list[float] = []
    per_token_kv_append_seconds: list[float] = []
    compute_loop_started = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="matrixflow-qwen3-kv-spill-") as spill_directory:
        spill_path = Path(spill_directory) / "qwen3-kv-pages.bin"
        with TieredPagedKVPayloadCache(
            kv_bytes_per_token=kv_bytes_per_token,
            page_tokens=page_tokens,
            host_pages=2,
            nvme_pages=1,
            disk_path=spill_path,
        ) as payload_cache:
            sequence_id = "qwen3-layer0-prompt"
            payload_cache.create_sequence(sequence_id)
            for position, (token_id, embedding) in enumerate(zip(input_ids, embedding_batch)):
                token_compute_started = time.perf_counter()
                normalized = rms_norm(embedding, tensors["input_layernorm"], epsilon)
                query = (tensors["q_proj"] @ normalized).reshape(q_heads, head_dim)
                key = (tensors["k_proj"] @ normalized).reshape(kv_heads, head_dim)
                value = (tensors["v_proj"] @ normalized).reshape(kv_heads, head_dim)
                query = rms_norm(query, tensors["q_norm"], epsilon)
                key = rms_norm(key, tensors["k_norm"], epsilon)
                query = apply_qwen3_rope(query, position, rope_theta=rope_theta)
                key = apply_qwen3_rope(key, position, rope_theta=rope_theta)

                key_steps.append(key)
                value_steps.append(value)
                attended, probabilities = causal_gqa_decode_step(
                    query,
                    torch.stack(key_steps),
                    torch.stack(value_steps),
                    num_query_heads=q_heads,
                    num_kv_heads=kv_heads,
                    head_dim=head_dim,
                )
                post_attention = embedding + tensors["o_proj"] @ attended
                moe_input = rms_norm(
                    post_attention,
                    tensors["post_attention_layernorm"],
                    epsilon,
                )
                router_logits = tensors["router"] @ moe_input
                ids, weights = select_topk(
                    router_logits.numpy(),
                    top_k,
                    norm_topk_prob=bool(config.get("norm_topk_prob", True)),
                    routed_scaling_factor=float(config.get("routed_scaling_factor", 1.0)),
                )
                route_ids.append([int(value) for value in ids.tolist()])
                route_weights.append([float(value) for value in weights.tolist()])

                probability_error = float(
                    torch.max(torch.abs(probabilities.sum(dim=-1) - 1.0)).item()
                )
                attention_sum_error_max = max(attention_sum_error_max, probability_error)
                if not torch.isfinite(probabilities).all() or probability_error > 1e-5:
                    raise CheckpointMetadataError(
                        f"causal attention probabilities failed at position {position}"
                    )

                key_bf16 = key.to(torch.bfloat16).contiguous()
                value_bf16 = value.to(torch.bfloat16).contiguous()
                payload = (
                    key_bf16.view(torch.uint8).numpy().tobytes()
                    + value_bf16.view(torch.uint8).numpy().tobytes()
                )
                if len(payload) != kv_bytes_per_token:
                    raise CheckpointMetadataError("unexpected serialized BF16 K/V byte count")
                per_token_compute_seconds.append(time.perf_counter() - token_compute_started)
                kv_append_started = time.perf_counter()
                payload_cache.append(sequence_id, [payload])
                per_token_kv_append_seconds.append(time.perf_counter() - kv_append_started)
                expected_payloads.append(payload)
                payload_hashes.append(hashlib.sha256(payload).hexdigest())

                page_ids = list(payload_cache.cache.sequences[sequence_id])
                page_count = len(page_ids)
                expected_page_count = math.ceil((position + 1) / page_tokens)
                if page_count != expected_page_count:
                    raise CheckpointMetadataError(
                        f"page count {page_count} != expected {expected_page_count} at position {position}"
                    )
                if position == page_tokens - 1:
                    page_count_after_token_16 = page_count
                if position == page_tokens:
                    page_count_after_token_17 = page_count
                cache_updates.append({
                    "position": position,
                    "token_id": int(token_id),
                    "cache_sequence_length": position + 1,
                    "attention_probability_shape": list(probabilities.shape),
                    "attention_probability_sum_max_error": probability_error,
                    "logical_page_count": page_count,
                    "logical_page_ids": page_ids,
                    "bf16_kv_payload_bytes": len(payload),
                })

            layer0_compute_loop_seconds = time.perf_counter() - compute_loop_started
            readback_started = time.perf_counter()
            roundtrip_payloads = [
                payload_cache.read_token(sequence_id, index)
                for index in range(len(expected_payloads))
            ]
            payload_roundtrip_exact = roundtrip_payloads == expected_payloads
            if not payload_roundtrip_exact:
                raise CheckpointMetadataError("17-token K/V memory-tier readback was not byte exact")
            expected_sequence = b"".join(expected_payloads)
            full_sequence_roundtrip = payload_cache.read_sequence(sequence_id)
            if full_sequence_roundtrip != expected_sequence:
                raise CheckpointMetadataError("contiguous K/V sequence readback differs from payloads")

            payload_readback_seconds = time.perf_counter() - readback_started

            # Spill the oldest full page to the filesystem tier, read the
            # complete mixed-tier sequence, then fetch it back into host RAM.
            page_ids = list(payload_cache.cache.sequences[sequence_id])
            spill_page_id = page_ids[0]
            spill_started = time.perf_counter()
            payload_cache.spill_page(spill_page_id)
            spill_seconds = time.perf_counter() - spill_started
            spilled_sequence = payload_cache.read_sequence(sequence_id)
            spill_exact = spilled_sequence == expected_sequence
            spill_snapshot = payload_cache.stats()
            if not spill_exact:
                raise CheckpointMetadataError("sequence read after HOST->NVME spill was not byte exact")
            if payload_cache.cache.pages[spill_page_id].tier != CacheTier.NVME:
                raise CheckpointMetadataError("spilled page metadata did not move to NVME tier")

            fetch_started = time.perf_counter()
            payload_cache.fetch_page(spill_page_id)
            fetch_page_seconds = time.perf_counter() - fetch_started
            restored_sequence = payload_cache.read_sequence(sequence_id)
            restore_exact = restored_sequence == expected_sequence
            if not restore_exact:
                raise CheckpointMetadataError("sequence read after NVME->HOST fetch was not byte exact")
            if payload_cache.cache.pages[spill_page_id].tier != CacheTier.HOST:
                raise CheckpointMetadataError("fetched page metadata did not return to HOST tier")

            store_report = payload_cache.stats()
            page_ids = list(payload_cache.cache.sequences[sequence_id])
            page_table = [
                {
                    "logical_page_index": page_index,
                    "page_id": page_id,
                    "token_count": int(payload_cache.cache.pages[page_id].token_count),
                    "tier": payload_cache.cache.pages[page_id].tier.name.lower(),
                }
                for page_index, page_id in enumerate(page_ids)
            ]
            store_report.update({
                "tokens_written": len(expected_payloads),
                "kv_bytes_per_token_bf16": kv_bytes_per_token,
                "payload_bytes_written": sum(map(len, expected_payloads)),
                "payload_bytes_read_back": sum(map(len, roundtrip_payloads)),
                "sequence_bytes_read_back": len(full_sequence_roundtrip),
                "roundtrip_byte_exact": payload_roundtrip_exact,
                "sequence_roundtrip_byte_exact": full_sequence_roundtrip == expected_sequence,
                "token_payload_sha256": payload_hashes,
                "page_table": page_table,
                "page_count_after_token_16": page_count_after_token_16,
                "page_count_after_token_17": page_count_after_token_17,
                "host_nvme_transfer_test": {
                    "spilled_page_id": spill_page_id,
                    "page_bytes_transferred_each_direction": payload_cache.page_bytes,
                    "spill_sequence_byte_exact": spill_exact,
                    "fetch_sequence_byte_exact": restore_exact,
                    "page_tier_while_spilled": "nvme",
                    "page_tier_after_fetch": "host",
                    "spill_snapshot": {
                        "host_pages": spill_snapshot["host_payload_store"]["allocated_pages"],
                        "nvme_pages": spill_snapshot["nvme_payload_store"]["allocated_pages"],
                        "page_tiers": spill_snapshot["page_tiers"],
                    },
                    "filesystem_io_after_both_transfers": store_report["nvme_payload_store"],
                    "transfer_accounting": store_report["transfers"],
                    "file_backing_label": "ordinary filesystem file I/O; not verified physical NVMe",
                },
                "logical_payload_bytes": len(expected_sequence),
                "physical_allocated_bytes": store_report["allocator"]["physical_bytes"],
                "payload_internal_fragmentation_bytes": store_report["allocator"]["internal_fragmentation_bytes"],
                "page_bytes": payload_cache.page_bytes,
            })

    sorted_token_times = sorted(per_token_compute_seconds)
    timing = {
        "scope": "single 17-token layer-0 prefill; checkpoint fetch excluded from compute throughput",
        "measurement_method": "perf_counter around each token's QKV, Q/K norm, RoPE, causal GQA, O projection, residual, post-attention norm and router; KV payload append timed separately",
        "model_tensor_fetch_seconds": model_tensor_fetch_seconds,
        "layer0_compute_loop_seconds": layer0_compute_loop_seconds,
        "layer0_compute_tokens_per_second": len(input_ids) / sum(per_token_compute_seconds),
        "per_token_compute_ms_mean": statistics.mean(per_token_compute_seconds) * 1000.0,
        "per_token_compute_ms_median": statistics.median(per_token_compute_seconds) * 1000.0,
        "per_token_compute_ms_p95": sorted_token_times[min(len(sorted_token_times) - 1, math.ceil(0.95 * len(sorted_token_times)) - 1)] * 1000.0,
        "kv_payload_append_seconds_total": sum(per_token_kv_append_seconds),
        "kv_payload_append_ms_mean": statistics.mean(per_token_kv_append_seconds) * 1000.0,
        "kv_payload_readback_seconds": payload_readback_seconds,
        "filesystem_spill_seconds": spill_seconds,
        "filesystem_fetch_seconds": fetch_page_seconds,
        "end_to_end_run_seconds_including_checkpoint_fetch": time.perf_counter() - run_started,
        "warmup_passes": 0,
        "repetitions": 1,
        "warning": "single-pass GitHub-hosted CPU result; indicative only, not full-model generation throughput",
    }

    return {
        "repo_id": repo_id,
        "revision": revision,
        "layer": 0,
        "prompt": {
            "text": prompt_text,
            "construction": prompt_mode,
            "text_token_count": len(text_ids),
            "bos_token_id": int(bos_token_id),
            "input_ids": input_ids,
            "input_token_count_including_bos": len(input_ids),
            "tokenizer_json_bytes": len(tokenizer_bytes),
            "tokenizer_json_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
        },
        "execution": {
            "attention_query_heads": q_heads,
            "attention_kv_heads": kv_heads,
            "head_dim": head_dim,
            "rope_theta": rope_theta,
            "positions": [0, len(input_ids) - 1],
            "final_attention_probability_shape": cache_updates[-1]["attention_probability_shape"],
            "max_attention_probability_sum_error": attention_sum_error_max,
            "all_attention_probabilities_normalized": attention_sum_error_max <= 1e-5,
            "router_top_k_per_token": top_k,
            "router_selected_expert_ids_per_token": route_ids,
            "unique_router_expert_union_count": len({item for row in route_ids for item in row}),
            "scope": (
                "17 supplied prompt tokens through real checkpoint layer-0 QKV, Q/K norm, "
                "RoPE, sequential causal GQA, attention output/residual, post-attention RMSNorm "
                "and router; no expert MLP or later transformer layers"
            ),
        },
        "kv_cache": {
            "updates": cache_updates,
            "final_sequence_length": len(input_ids),
            "fp32_reference_bytes": (
                len(input_ids) * 2 * kv_heads * head_dim * 4
            ),
            "equivalent_bf16_payload_bytes": len(input_ids) * kv_bytes_per_token,
        },
        "kv_payload_store": store_report,
        "timing": timing,
        "selected_tensor_payload_bytes": sum(
            record["payload_bytes"] for record in selected_tensor_records
        ),
        "selected_tensor_count": len(selected_tensor_records),
        "unique_safetensors_shards": sorted({
            record["shard"] for record in selected_tensor_records
        }),
        "full_embedding_matrix_downloaded": False,
        "full_checkpoint_downloaded": False,
        "limitations": [
            "one decoder layer only",
            "prompt tokens are supplied together; this is not autoregressive generation",
            "router is evaluated but expert MLP projections are not fetched or executed",
            "filesystem spill uses explicit file reads, writes and fsync; the runner does not prove physical NVMe media",
            "single-pass layer-0 throughput is preliminary and is not full-model generation speed",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        repo_root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo_root / "experiments" / "moe_expert_v1"))
        report = run_page_boundary_prefill(repo_id=args.repo_id, revision=args.revision)
    except (CheckpointMetadataError, RuntimeError, ValueError) as exc:
        print(f"Qwen3 KV page-boundary prefill failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
