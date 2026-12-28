#!/usr/bin/env python3
"""Two-token Qwen3 layer-0 decode with real tokenizer, RoPE and KV updates.

This is a bounded CPU reference, not full-model generation. It tokenizes a short
word using the pinned checkpoint tokenizer, prepends the configured BOS token,
fetches only those two embedding rows and layer-0 weights, then runs the layer
sequentially so token 1 attends to the K/V cached from token 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from checkpoint_metadata import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    CheckpointMetadataError,
    _config_dimensions,
    fetch_bytes,
    fetch_json,
    fetch_safetensors_header_info,
)
from checkpoint_qwen3_layer0_forward import (
    fetch_checkpoint_tensor,
    fetch_embedding_row,
    rms_norm,
)
from checkpoint_matrixflow_fp4_lattice_smoke import (
    _expert_local_lattice_batch,
    output_metrics,
)
from checkpoint_sparse_layer_smoke import select_topk
from kv_payload_store import PagedKVPayloadCache


def select_one_token_text(tokenizer: Any) -> tuple[str, int]:
    """Choose a readable candidate that the pinned tokenizer encodes as one ID."""
    candidates = ("Hello", "Hi", "Yes", "The", "world", "1", "?", "A", "OK", "!")
    for text in candidates:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) == 1:
            return text, int(ids[0])
    raise CheckpointMetadataError(
        "could not find a one-token text among the bounded tokenizer candidates"
    )


def apply_qwen3_rope(
    values: torch.Tensor,
    position: int,
    *,
    rope_theta: float,
) -> torch.Tensor:
    """Qwen3 default RoPE for [heads, head_dim], matching rotate_half semantics."""
    if values.ndim != 2 or values.shape[-1] % 2:
        raise ValueError("RoPE input must be [heads, even_head_dim]")
    if position < 0 or rope_theta <= 0:
        raise ValueError("RoPE position and theta must be valid")
    head_dim = values.shape[-1]
    inv_freq = 1.0 / (
        rope_theta ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        )
    )
    frequencies = inv_freq * float(position)
    embedding = torch.cat((frequencies, frequencies), dim=-1)
    cos = embedding.cos()
    sin = embedding.sin()
    half = head_dim // 2
    rotated_half = torch.cat((-values[:, half:], values[:, :half]), dim=-1)
    return (values * cos.unsqueeze(0)) + (rotated_half * sin.unsqueeze(0))


def causal_gqa_decode_step(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend one query to the complete K/V cache after appending current K/V."""
    if query.shape != (num_query_heads, head_dim):
        raise ValueError("query shape does not match configured query heads")
    if key_cache.ndim != 3 or value_cache.shape != key_cache.shape:
        raise ValueError("K/V caches must have matching [sequence,kv_heads,head_dim] shapes")
    if key_cache.shape[1:] != (num_kv_heads, head_dim):
        raise ValueError("K/V cache head geometry mismatch")
    if key_cache.shape[0] <= 0:
        raise ValueError("attention requires at least one visible key")
    if num_query_heads % num_kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    groups = num_query_heads // num_kv_heads
    keys = key_cache.repeat_interleave(groups, dim=1)
    values = value_cache.repeat_interleave(groups, dim=1)
    scores = (keys * query.unsqueeze(0)).sum(dim=-1).transpose(0, 1)
    scores = scores / math.sqrt(head_dim)
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32)
    attended = (probabilities.unsqueeze(-1) * values.permute(1, 0, 2)).sum(dim=1)
    return attended.reshape(-1), probabilities


def load_tokenizer_ids(base_url: str, bos_token_id: int) -> tuple[list[int], dict[str, Any]]:
    """Fetch tokenizer.json (not model weights) and build BOS + one real text token."""
    raw = fetch_bytes(f"{base_url}/tokenizer.json", limit=64 * 1024 * 1024)
    try:
        tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        tokenizer = tokenizer.compile()
    except Exception as exc:
        raise CheckpointMetadataError(f"could not parse pinned tokenizer.json: {exc}") from exc
    text, token_id = select_one_token_text(tokenizer)
    return [int(bos_token_id), token_id], {
        "source": "pinned checkpoint tokenizer.json",
        "input_text": text,
        "bos_token_id": int(bos_token_id),
        "text_token_id": token_id,
        "tokenizer_json_bytes": len(raw),
        "tokenizer_json_sha256": hashlib.sha256(raw).hexdigest(),
        "full_embedding_matrix_downloaded": False,
    }


def run_two_token_decode(
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    layer: int = 0,
    rank: int = 32,
) -> dict[str, Any]:
    from matrixflow_int4 import pack_signed_int4, packed_int4_linear_groupwise
    from matrixflow_moe_lattice import _expert_residual_view
    from checkpoint_matrixflow_fp4_lattice_smoke import _load_projection_bank

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    base = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    config = fetch_json(f"{base}/config.json")
    dims = _config_dimensions(config)
    if layer != 0:
        raise CheckpointMetadataError("the initial sequential decode test is pinned to layer 0")
    if config.get("attention_bias", False):
        raise CheckpointMetadataError("attention bias path is not implemented")
    if config.get("rope_scaling") is not None:
        raise CheckpointMetadataError("this test supports the checkpoint's default unscaled RoPE only")
    if config.get("hidden_act", "silu") != "silu":
        raise CheckpointMetadataError("only SiLU experts are supported")
    if config.get("decoder_sparse_step", 1) != 1:
        raise CheckpointMetadataError("layer 0 must be a sparse MoE layer")

    bos_token_id = config.get("bos_token_id")
    if bos_token_id is None:
        raise CheckpointMetadataError("config has no bos_token_id")
    input_ids, tokenizer_report = load_tokenizer_ids(base, int(bos_token_id))
    if len(input_ids) != 2 or input_ids[0] != int(bos_token_id):
        raise CheckpointMetadataError("expected exactly BOS plus one real text token")

    hidden = dims["hidden_size"]
    intermediate = dims["expert_intermediate"]
    q_heads = dims["attention_heads"]
    kv_heads = dims["kv_heads"]
    head_dim = dims["head_dim"]
    experts = dims["experts"]
    top_k = dims["top_k"]
    vocab_size = int(config["vocab_size"])
    epsilon = float(config.get("rms_norm_eps", 1e-6))
    rope_theta = float(config.get("rope_theta", 10000.0))
    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
    index = fetch_json(f"{base}/model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map")

    selected_tensor_records = []
    embeddings = []
    for token_id in input_ids:
        embedding, record = fetch_embedding_row(
            base_url=base,
            weight_map=weight_map,
            header_cache=header_cache,
            token_id=token_id,
            vocab_size=vocab_size,
            hidden_size=hidden,
        )
        embeddings.append(embedding)
        selected_tensor_records.append(record)
    embedding_batch = torch.stack(embeddings)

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

    # Sequential decode: position 0 is cached before position 1 is processed.
    key_cache_steps: list[torch.Tensor] = []
    value_cache_steps: list[torch.Tensor] = []
    moe_inputs = []
    attention_outputs = []
    attention_probability_rows = []
    cache_records = []
    rope_changes = []
    for position, embedding in enumerate(embedding_batch):
        normalized = rms_norm(embedding, tensors["input_layernorm"], epsilon)
        query = (tensors["q_proj"] @ normalized).reshape(q_heads, head_dim)
        key = (tensors["k_proj"] @ normalized).reshape(kv_heads, head_dim)
        value = (tensors["v_proj"] @ normalized).reshape(kv_heads, head_dim)
        query = rms_norm(query, tensors["q_norm"], epsilon)
        key = rms_norm(key, tensors["k_norm"], epsilon)
        query_before_rope = query.clone()
        key_before_rope = key.clone()
        query = apply_qwen3_rope(query, position, rope_theta=rope_theta)
        key = apply_qwen3_rope(key, position, rope_theta=rope_theta)
        rope_changes.append({
            "position": position,
            "query_delta_norm": float(torch.linalg.vector_norm(query - query_before_rope).item()),
            "key_delta_norm": float(torch.linalg.vector_norm(key - key_before_rope).item()),
        })
        key_cache_steps.append(key)
        value_cache_steps.append(value)
        key_cache = torch.stack(key_cache_steps)
        value_cache = torch.stack(value_cache_steps)
        attended, probabilities = causal_gqa_decode_step(
            query, key_cache, value_cache,
            num_query_heads=q_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
        )
        attention_output = tensors["o_proj"] @ attended
        post_attention_residual = embedding + attention_output
        moe_input = rms_norm(
            post_attention_residual,
            tensors["post_attention_layernorm"],
            epsilon,
        )
        attention_outputs.append(post_attention_residual)
        moe_inputs.append(moe_input)
        attention_probability_rows.append(probabilities)
        cache_records.append({
            "position": position,
            "cache_sequence_length": int(key_cache.shape[0]),
            "key_shape": list(key_cache.shape),
            "value_shape": list(value_cache.shape),
            "key_cache_fp32_bytes": key_cache.numel() * 4,
            "value_cache_fp32_bytes": value_cache.numel() * 4,
            "bf16_kv_bytes_for_layer": 2 * key_cache.numel() * 2,
            "causal_attention_probabilities_shape": list(probabilities.shape),
            "causal_attention_probabilities": probabilities.tolist(),
        })

    # Serialize the actual per-token K/V tensors in the model's BF16 cache
    # format and round-trip them through a bounded file-backed page store.
    kv_bytes_per_token = 2 * kv_heads * head_dim * 2
    serialized_kv_payloads = []
    for key, value in zip(key_cache_steps, value_cache_steps):
        key_bf16 = key.to(torch.bfloat16).contiguous()
        value_bf16 = value.to(torch.bfloat16).contiguous()
        key_bytes = key_bf16.view(torch.uint8).numpy().tobytes()
        value_bytes = value_bf16.view(torch.uint8).numpy().tobytes()
        serialized_kv_payloads.append(key_bytes + value_bytes)
    if any(len(payload) != kv_bytes_per_token for payload in serialized_kv_payloads):
        raise CheckpointMetadataError("serialized K/V token payload has an unexpected byte count")

    with PagedKVPayloadCache(
        kv_bytes_per_token=kv_bytes_per_token,
        page_tokens=16,
        max_pages=2,
        backing="file",
    ) as payload_cache:
        payload_cache.create_sequence("qwen3-layer0")
        for payload in serialized_kv_payloads:
            payload_cache.append("qwen3-layer0", [payload])
        roundtrip_payloads = [
            payload_cache.read_token("qwen3-layer0", index)
            for index in range(len(serialized_kv_payloads))
        ]
        kv_payload_roundtrip_exact = (
            roundtrip_payloads == serialized_kv_payloads
        )
        if not kv_payload_roundtrip_exact:
            raise CheckpointMetadataError("file-backed KV payload round trip was not byte exact")
        kv_payload_store_report = payload_cache.stats()
        kv_payload_store_report.update({
            "tokens_written": len(serialized_kv_payloads),
            "kv_bytes_per_token_bf16": kv_bytes_per_token,
            "payload_bytes_written": sum(map(len, serialized_kv_payloads)),
            "payload_bytes_read_back": sum(map(len, roundtrip_payloads)),
            "roundtrip_byte_exact": kv_payload_roundtrip_exact,
            "token_payload_sha256": [
                hashlib.sha256(payload).hexdigest()
                for payload in serialized_kv_payloads
            ],
        })

    moe_inputs_tensor = torch.stack(moe_inputs)
    residual_tensor = torch.stack(attention_outputs)

    router_logits = moe_inputs_tensor @ tensors["router"].T
    route_ids: list[list[int]] = []
    route_weights: list[list[float]] = []
    for token_index in range(2):
        ids, weights = select_topk(
            router_logits[token_index].numpy(),
            top_k,
            norm_topk_prob=bool(config.get("norm_topk_prob", True)),
            routed_scaling_factor=float(config.get("routed_scaling_factor", 1.0)),
        )
        route_ids.append(ids.tolist())
        route_weights.append(weights.tolist())
    expert_union = sorted({expert_id for ids in route_ids for expert_id in ids})
    expert_to_slot = {expert_id: slot for slot, expert_id in enumerate(expert_union)}
    route_slots = torch.tensor(
        [[expert_to_slot[expert] for expert in ids] for ids in route_ids],
        dtype=torch.long,
    )
    route_tensor = torch.tensor(route_weights, dtype=torch.float32)

    banks: dict[str, torch.Tensor] = {}
    expert_records = []
    for projection, shape in {
        "gate_proj": [intermediate, hidden],
        "up_proj": [intermediate, hidden],
        "down_proj": [hidden, intermediate],
    }.items():
        bank, records = _load_projection_bank(
            base_url=base,
            weight_map=weight_map,
            header_cache=header_cache,
            layer=layer,
            expert_ids=expert_union,
            projection=projection,
            shape=shape,
        )
        banks[projection] = bank
        expert_records.extend(records)
    selected_tensor_records.extend(expert_records)

    batch_size = len(input_ids)
    union_size = len(expert_union)

    def route_union(outputs: torch.Tensor) -> torch.Tensor:
        token_index = torch.arange(batch_size).unsqueeze(1)
        selected = outputs[token_index, route_slots]
        return (selected * route_tensor.unsqueeze(-1)).sum(dim=1)

    # BF16-checkpoint selected-expert reference (FP32 CPU arithmetic).
    gate_ref = torch.stack([
        moe_inputs_tensor @ banks["gate_proj"][slot].T
        for slot in range(union_size)
    ], dim=1)
    up_ref = torch.stack([
        moe_inputs_tensor @ banks["up_proj"][slot].T
        for slot in range(union_size)
    ], dim=1)
    hidden_ref = F.silu(gate_ref) * up_ref
    down_ref = torch.stack([
        torch.stack([
            hidden_ref[token_index, slot] @ banks["down_proj"][slot].T
            for slot in range(union_size)
        ])
        for token_index in range(batch_size)
    ])
    moe_reference = route_union(down_ref)
    block_reference = residual_tensor + moe_reference

    # MatrixFlow grouped signed-INT4.
    int4_banks = {}
    int4_storage_bytes = 0
    for projection, bank in banks.items():
        out_features, in_features = bank.shape[1:]
        packed = pack_signed_int4(
            bank.reshape(union_size * out_features, in_features),
            group_size=128,
        )
        int4_banks[projection] = packed
        int4_storage_bytes += packed.storage_nbytes

    def int4_union_forward(
        projection: str, inputs_batch: torch.Tensor, out_features: int
    ) -> torch.Tensor:
        packed = int4_banks[projection]
        return torch.stack([
            torch.stack([
                packed_int4_linear_groupwise(
                    (
                        inputs_batch[token_index]
                        if inputs_batch.ndim == 2
                        else inputs_batch[token_index, slot]
                    ),
                    _expert_residual_view(packed, slot, out_features),
                )
                for slot in range(union_size)
            ])
            for token_index in range(batch_size)
        ])

    int4_gate = int4_union_forward("gate_proj", moe_inputs_tensor, intermediate)
    int4_up = int4_union_forward("up_proj", moe_inputs_tensor, intermediate)
    int4_hidden = F.silu(int4_gate) * int4_up
    int4_down = int4_union_forward(
        "down_proj", int4_hidden, hidden
    )
    moe_int4 = route_union(int4_down)
    block_int4 = residual_tensor + moe_int4

    # MatrixFlow expert-local rank-32 lattice + quality-gated INT4 residual.
    lattice_gate, gate_records = _expert_local_lattice_batch(
        banks["gate_proj"], moe_inputs_tensor, rank=rank
    )
    lattice_up, up_records = _expert_local_lattice_batch(
        banks["up_proj"], moe_inputs_tensor, rank=rank
    )
    lattice_hidden = F.silu(lattice_gate) * lattice_up
    lattice_down, down_records = _expert_local_lattice_batch(
        banks["down_proj"], lattice_hidden, rank=rank
    )
    moe_hybrid = route_union(lattice_down)
    block_hybrid = residual_tensor + moe_hybrid
    lattice_records = {
        "gate_proj": gate_records,
        "up_proj": up_records,
        "down_proj": down_records,
    }
    hybrid_storage_bytes = sum(
        item["storage_bytes"]
        for records in lattice_records.values()
        for item in records
    )
    hybrid_modes = {
        projection: sorted(set(item["mode"] for item in records))
        for projection, records in lattice_records.items()
    }
    dense_bf16_storage = sum(bank.numel() * 2 for bank in banks.values())

    payload_bytes = sum(record["payload_bytes"] for record in selected_tensor_records)
    per_token_metrics = []
    for token_index in range(batch_size):
        per_token_metrics.append({
            "position": token_index,
            "token_id": input_ids[token_index],
            "expert_ids": route_ids[token_index],
            "moe_signed_int4": output_metrics(
                moe_reference[token_index], moe_int4[token_index]
            ),
            "moe_rank32_hybrid": output_metrics(
                moe_reference[token_index], moe_hybrid[token_index]
            ),
            "block_signed_int4": output_metrics(
                block_reference[token_index], block_int4[token_index]
            ),
            "block_rank32_hybrid": output_metrics(
                block_reference[token_index], block_hybrid[token_index]
            ),
        })
    return {
        "repo_id": repo_id,
        "revision": revision,
        "layer": 0,
        "tokenizer": tokenizer_report,
        "input_ids": input_ids,
        "input_text": tokenizer_report["input_text"],
        "activation_source": "checkpoint token embeddings -> sequential layer-0 RMSNorm/QKV/QK norm/RoPE/GQA with per-step KV append -> attention residual -> post-attention RMSNorm",
        "rope": {
            "rope_theta": rope_theta,
            "rope_scaling": config.get("rope_scaling"),
            "position_ids": [0, 1],
            "per_position_changes": rope_changes,
            "implementation_reference": "Transformers v4.51.0 Qwen3MoeRotaryEmbedding and apply_rotary_pos_emb",
        },
        "kv_cache": {
            "updates": cache_records,
            "final_sequence_length": int(torch.stack(key_cache_steps).shape[0]),
            "layer_index": 0,
            "fp32_reference_storage_bytes": (
                torch.stack(key_cache_steps).numel() * 4
                + torch.stack(value_cache_steps).numel() * 4
            ),
            "equivalent_bf16_storage_bytes": (
                2 * torch.stack(key_cache_steps).numel() * 2
            ),
            "note": "the CPU reference keeps projected K/V in FP32; BF16 bytes are separately reported as the model-format cache budget",
        },
        "kv_payload_store": kv_payload_store_report,
        "attention": {
            "query_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "num_kv_groups": q_heads // kv_heads,
            "probability_shapes": [list(x.shape) for x in attention_probability_rows],
            "causal_mask_verified_by_cache_lengths": [1, 2],
        },
        "router": {
            "selected_expert_ids_per_token": route_ids,
            "selected_weights_per_token": route_weights,
            "expert_union": expert_union,
            "expert_union_count": union_size,
        },
        "selected_tensor_payload_bytes": payload_bytes,
        "selected_tensor_payload_mib": round(payload_bytes / 1024**2, 4),
        "unique_safetensors_shards": sorted(header_cache),
        "full_embedding_matrix_downloaded": False,
        "full_checkpoint_downloaded": False,
        "moe_output_metrics": {
            "signed_int4": output_metrics(moe_reference, moe_int4),
            "rank32_expert_local_hybrid": output_metrics(
                moe_reference, moe_hybrid
            ),
        },
        "decoder_block_output_metrics": {
            "signed_int4": output_metrics(block_reference, block_int4),
            "rank32_expert_local_hybrid": output_metrics(
                block_reference, block_hybrid
            ),
        },
        "per_token_metrics": per_token_metrics,
        "storage": {
            "dense_bf16_expert_union_bytes": dense_bf16_storage,
            "signed_int4_expert_union_bytes": int4_storage_bytes,
            "signed_int4_ratio_vs_bf16": dense_bf16_storage / max(1, int4_storage_bytes),
            "rank32_hybrid_expert_union_bytes": hybrid_storage_bytes,
            "rank32_hybrid_ratio_vs_bf16": dense_bf16_storage / max(1, hybrid_storage_bytes),
            "rank32_hybrid_modes": hybrid_modes,
        },
        "timings_seconds": {
            "note": "CPU diagnostic timing; not a throughput benchmark",
        },
        "scope": "two real tokenizer IDs, one actual layer-0 sequential decode path, positions 0 and 1, one MoE layer; not full-model generation",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        repo_root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo_root / "experiments" / "moe_expert_v1"))
        report = run_two_token_decode(
            repo_id=args.repo_id,
            revision=args.revision,
            rank=args.rank,
        )
    except (CheckpointMetadataError, RuntimeError, ValueError) as exc:
        print(f"Qwen3 two-token sequential decode failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
