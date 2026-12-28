#!/usr/bin/env python3
"""Run one real Qwen3-MoE layer-0 token from checkpoint embedding to routed MoE.

The test fetches a single embedding row, layer-0 attention/norm weights,
the real router and only its selected experts. It executes one-token
grouped-query attention at position zero, the attention residual, post-attention
RMSNorm, and the routed expert block on CPU. It does not download the full
embedding matrix or full model checkpoint.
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

from checkpoint_metadata import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    CheckpointMetadataError,
    _config_dimensions,
    fetch_json,
    fetch_safetensors_header_info,
    fetch_safetensors_tensor_payload,
    fetch_safetensors_tensor_slice_payload,
)
from checkpoint_expert_smoke import decode_safetensors_array
from checkpoint_sparse_layer_smoke import select_topk
from checkpoint_matrixflow_fp4_lattice_smoke import (
    _expert_local_lattice_projection,
    output_metrics,
)


_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}


def rms_norm(inputs: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    values = inputs.to(torch.float32)
    scale = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + epsilon)
    return values * scale * weight.to(torch.float32)


def fetch_checkpoint_tensor(
    *,
    base_url: str,
    weight_map: dict[str, str],
    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]],
    name: str,
    expected_shape: list[int],
    max_bytes: int = 32 * 1024 * 1024,
) -> tuple[torch.Tensor, dict[str, Any]]:
    shard = weight_map.get(name)
    if not isinstance(shard, str) or "/" in shard or not shard.endswith(".safetensors"):
        raise CheckpointMetadataError(f"checkpoint index is missing {name}")
    if shard not in header_cache:
        header_cache[shard] = fetch_safetensors_header_info(f"{base_url}/{shard}")
    header_length, tensors = header_cache[shard]
    metadata = tensors.get(name)
    if metadata is None:
        raise CheckpointMetadataError(f"{shard} header lacks indexed tensor {name}")
    if metadata.get("shape") != expected_shape:
        raise CheckpointMetadataError(
            f"{name}: expected shape {expected_shape}, got {metadata.get('shape')}"
        )
    dtype = metadata.get("dtype", "unknown")
    if dtype not in _DTYPE_BYTES:
        raise CheckpointMetadataError(f"{name}: unsupported dtype {dtype}")
    expected_bytes = math.prod(expected_shape) * _DTYPE_BYTES[dtype]
    if expected_bytes > max_bytes:
        raise CheckpointMetadataError(
            f"{name}: payload {expected_bytes} exceeds bounded full-tensor limit {max_bytes}"
        )
    payload = fetch_safetensors_tensor_payload(
        f"{base_url}/{shard}", header_length, metadata, max_bytes=max_bytes
    )
    if len(payload) != expected_bytes:
        raise CheckpointMetadataError(
            f"{name}: expected {expected_bytes} bytes, received {len(payload)}"
        )
    tensor = torch.from_numpy(
        np.ascontiguousarray(
            decode_safetensors_array(payload, dtype, expected_shape)
        )
    ).to(torch.float32)
    record = {
        "name": name,
        "shard": shard,
        "dtype": dtype,
        "shape": expected_shape,
        "payload_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return tensor, record


def fetch_embedding_row(
    *,
    base_url: str,
    weight_map: dict[str, str],
    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]],
    token_id: int,
    vocab_size: int,
    hidden_size: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    name = "model.embed_tokens.weight"
    if not 0 <= token_id < vocab_size:
        raise CheckpointMetadataError(
            f"token_id {token_id} outside embedding vocabulary size {vocab_size}"
        )
    shard = weight_map.get(name)
    if not isinstance(shard, str) or "/" in shard or not shard.endswith(".safetensors"):
        raise CheckpointMetadataError(f"checkpoint index is missing {name}")
    if shard not in header_cache:
        header_cache[shard] = fetch_safetensors_header_info(f"{base_url}/{shard}")
    header_length, tensors = header_cache[shard]
    metadata = tensors.get(name)
    if metadata is None:
        raise CheckpointMetadataError(f"{shard} header lacks indexed tensor {name}")
    expected_shape = [vocab_size, hidden_size]
    if metadata.get("shape") != expected_shape:
        raise CheckpointMetadataError(
            f"{name}: expected shape {expected_shape}, got {metadata.get('shape')}"
        )
    dtype = metadata.get("dtype", "unknown")
    if dtype not in _DTYPE_BYTES:
        raise CheckpointMetadataError(f"{name}: unsupported dtype {dtype}")
    row_bytes = hidden_size * _DTYPE_BYTES[dtype]
    payload = fetch_safetensors_tensor_slice_payload(
        f"{base_url}/{shard}",
        header_length,
        metadata,
        token_id * row_bytes,
        row_bytes,
        max_bytes=1024 * 1024,
    )
    embedding = torch.from_numpy(
        np.ascontiguousarray(decode_safetensors_array(payload, dtype, [hidden_size]))
    ).to(torch.float32)
    record = {
        "name": name,
        "shard": shard,
        "dtype": dtype,
        "shape": [hidden_size],
        "token_id": token_id,
        "payload_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "read_mode": "one Safetensors row via byte-range slice; matrix not downloaded",
    }
    return embedding, record


def single_token_gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single position-zero token GQA, returning flattened attention and weights."""
    if query.shape != (num_query_heads, head_dim):
        raise ValueError("query shape does not match attention geometry")
    if key.shape != (num_kv_heads, head_dim) or value.shape != (num_kv_heads, head_dim):
        raise ValueError("key/value shapes do not match GQA geometry")
    if num_query_heads % num_kv_heads:
        raise ValueError("query heads must be divisible by key/value heads")
    groups = num_query_heads // num_kv_heads
    repeated_key = key.repeat_interleave(groups, dim=0)
    repeated_value = value.repeat_interleave(groups, dim=0)
    scores = (query * repeated_key).sum(dim=-1) / math.sqrt(head_dim)
    # There is one causal key at position zero, so each head's softmax is [1].
    weights = torch.softmax(scores.unsqueeze(-1), dim=-1)
    attended = (weights.unsqueeze(-1) * repeated_value.unsqueeze(1)).sum(dim=1)
    return attended.reshape(-1), weights.squeeze(-1)


def run_layer0_forward(
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    layer: int = 0,
    token_id: int | None = None,
    rank: int = 32,
) -> dict[str, Any]:
    from matrixflow_int4 import pack_signed_int4, packed_int4_linear_groupwise
    from matrixflow_moe_lattice import _expert_residual_view
    from checkpoint_matrixflow_fp4_lattice_smoke import _load_projection_bank

    if torch.cuda.is_available():
        torch.set_default_device("cpu")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    base = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    config = fetch_json(f"{base}/config.json")
    dims = _config_dimensions(config)
    if not 0 <= layer < dims["layers"]:
        raise CheckpointMetadataError(f"layer must be in [0, {dims['layers'] - 1}]")
    if layer != 0:
        raise CheckpointMetadataError("this initial model-produced activation test is pinned to layer 0")
    if config.get("decoder_sparse_step", 1) != 1:
        raise CheckpointMetadataError("layer 0 is not configured as a sparse MoE layer")
    if config.get("attention_bias", False):
        raise CheckpointMetadataError("attention bias path is not implemented in this first reference")
    if config.get("hidden_act", "silu") != "silu":
        raise CheckpointMetadataError("only SiLU MoE experts are supported")

    chosen_token_id = token_id
    if chosen_token_id is None:
        chosen_token_id = config.get("bos_token_id")
    if chosen_token_id is None:
        raise CheckpointMetadataError(
            "checkpoint config has no bos_token_id; supply an explicit --token-id"
        )

    hidden = dims["hidden_size"]
    intermediate = dims["expert_intermediate"]
    attention_heads = dims["attention_heads"]
    kv_heads = dims["kv_heads"]
    head_dim = dims["head_dim"]
    experts = dims["experts"]
    top_k = dims["top_k"]
    vocab_size = int(config.get("vocab_size", 0))
    if vocab_size <= 0:
        raise CheckpointMetadataError("checkpoint config has no valid vocab_size")
    epsilon = float(config.get("rms_norm_eps", 1e-6))
    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}

    embedding, embedding_record = fetch_embedding_row(
        base_url=base,
        weight_map=(index := fetch_json(f"{base}/model.safetensors.index.json"))["weight_map"],
        header_cache=header_cache,
        token_id=int(chosen_token_id),
        vocab_size=vocab_size,
        hidden_size=hidden,
    )
    weight_map = index["weight_map"]
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map")

    # Download only the tensors needed to produce the first MoE router input.
    tensor_specs = {
        "input_layernorm": ("model.layers.0.input_layernorm.weight", [hidden]),
        "q_proj": ("model.layers.0.self_attn.q_proj.weight", [attention_heads * head_dim, hidden]),
        "k_proj": ("model.layers.0.self_attn.k_proj.weight", [kv_heads * head_dim, hidden]),
        "v_proj": ("model.layers.0.self_attn.v_proj.weight", [kv_heads * head_dim, hidden]),
        "o_proj": ("model.layers.0.self_attn.o_proj.weight", [hidden, attention_heads * head_dim]),
        "q_norm": ("model.layers.0.self_attn.q_norm.weight", [head_dim]),
        "k_norm": ("model.layers.0.self_attn.k_norm.weight", [head_dim]),
        "post_attention_layernorm": ("model.layers.0.post_attention_layernorm.weight", [hidden]),
        "router": ("model.layers.0.mlp.gate.weight", [experts, hidden]),
    }
    tensors: dict[str, torch.Tensor] = {}
    tensor_records = [embedding_record]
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
        tensor_records.append(record)

    # First decoder-layer attention input and head-wise Q/K normalisation.
    layer_input_norm = rms_norm(embedding, tensors["input_layernorm"], epsilon)
    query = (tensors["q_proj"] @ layer_input_norm).reshape(attention_heads, head_dim)
    key = (tensors["k_proj"] @ layer_input_norm).reshape(kv_heads, head_dim)
    value = (tensors["v_proj"] @ layer_input_norm).reshape(kv_heads, head_dim)
    query = rms_norm(query, tensors["q_norm"], epsilon)
    key = rms_norm(key, tensors["k_norm"], epsilon)

    # At position zero, RoPE has cos=1 and sin=0, so q and k remain unchanged.
    # For a one-token causal sequence there is one visible key per query head.
    attention_vector, attention_probabilities = single_token_gqa_attention(
        query, key, value,
        num_query_heads=attention_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
    )
    attention_output = tensors["o_proj"] @ attention_vector
    post_attention_residual = embedding + attention_output
    moe_input = rms_norm(
        post_attention_residual,
        tensors["post_attention_layernorm"],
        epsilon,
    )

    # The real model router now sees a layer-produced hidden activation.
    router_logits = tensors["router"] @ moe_input
    selected_ids, selected_weights = select_topk(
        router_logits.numpy(),
        top_k,
        norm_topk_prob=bool(config.get("norm_topk_prob", True)),
        routed_scaling_factor=float(config.get("routed_scaling_factor", 1.0)),
    )
    expert_ids = selected_ids.tolist()
    route = torch.from_numpy(selected_weights.copy())

    # Range-fetch only the actual router-selected expert banks.
    banks: dict[str, torch.Tensor] = {}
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
            expert_ids=expert_ids,
            projection=projection,
            shape=shape,
        )
        banks[projection] = bank
        tensor_records.extend(records)

    # Full selected-expert FP32 reference from the actual checkpoint matrices.
    gate_ref = banks["gate_proj"] @ moe_input
    up_ref = banks["up_proj"] @ moe_input
    hidden_ref = F.silu(gate_ref) * up_ref
    down_ref = torch.stack([
        banks["down_proj"][i] @ hidden_ref[i]
        for i in range(top_k)
    ])
    moe_reference = (down_ref * route.unsqueeze(1)).sum(dim=0)
    block_reference = post_attention_residual + moe_reference

    # Existing MatrixFlow grouped signed-INT4 reference.
    int4_packed = {}
    int4_bytes = 0
    for projection, bank in banks.items():
        out_features, in_features = bank.shape[1:]
        packed = pack_signed_int4(
            bank.reshape(top_k * out_features, in_features),
            group_size=128,
        )
        int4_packed[projection] = packed
        int4_bytes += packed.storage_nbytes

    def int4_per_expert(
        projection: str,
        inputs: torch.Tensor,
        out_features: int,
    ) -> torch.Tensor:
        packed = int4_packed[projection]
        outputs = []
        for expert_index in range(top_k):
            view = _expert_residual_view(packed, expert_index, out_features)
            outputs.append(packed_int4_linear_groupwise(inputs if inputs.ndim == 1 else inputs[expert_index], view))
        return torch.stack(outputs)

    gate_int4 = int4_per_expert("gate_proj", moe_input, intermediate)
    up_int4 = int4_per_expert("up_proj", moe_input, intermediate)
    hidden_int4 = F.silu(gate_int4) * up_int4
    down_int4 = int4_per_expert("down_proj", hidden_int4, hidden)
    moe_int4 = (down_int4 * route.unsqueeze(1)).sum(dim=0)
    block_int4 = post_attention_residual + moe_int4

    # Existing MatrixFlow expert-local rank-32 lattice with quality-gated INT4 residual.
    started = time.perf_counter()
    gate_hybrid, gate_records = _expert_local_lattice_projection(
        banks["gate_proj"], moe_input, rank=rank,
        retain_base_for_diagnostics=False,
    )
    up_hybrid, up_records = _expert_local_lattice_projection(
        banks["up_proj"], moe_input, rank=rank,
        retain_base_for_diagnostics=False,
    )
    hidden_hybrid = F.silu(gate_hybrid) * up_hybrid
    down_hybrid, down_records = _expert_local_lattice_projection(
        banks["down_proj"], hidden_hybrid, rank=rank,
        retain_base_for_diagnostics=False,
    )
    moe_hybrid = (down_hybrid * route.unsqueeze(1)).sum(dim=0)
    block_hybrid = post_attention_residual + moe_hybrid
    hybrid_seconds = time.perf_counter() - started
    lattice_records = {
        "gate_proj": gate_records,
        "up_proj": up_records,
        "down_proj": down_records,
    }
    hybrid_bytes = sum(
        item["storage_bytes"]
        for records in lattice_records.values()
        for item in records
    )
    hybrid_modes = {
        projection: sorted(set(item["mode"] for item in records))
        for projection, records in lattice_records.items()
    }

    payload_bytes = sum(record["payload_bytes"] for record in tensor_records)
    dense_bf16_bytes = sum(bank.numel() * 2 for bank in banks.values())
    return {
        "repo_id": repo_id,
        "revision": revision,
        "layer": 0,
        "token_id": int(chosen_token_id),
        "token_source": "checkpoint config BOS token ID unless explicitly overridden",
        "activation_source": "real embedding row -> input RMSNorm -> layer-0 single-token GQA attention -> residual -> post-attention RMSNorm",
        "attention": {
            "query_heads": attention_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "num_kv_groups": attention_heads // kv_heads,
            "position_id": 0,
            "rotary_position_zero_identity": True,
            "causal_keys_per_query": 1,
            "attention_probability_min": float(attention_probabilities.min().item()),
            "attention_probability_max": float(attention_probabilities.max().item()),
            "input_embedding_norm": float(torch.linalg.vector_norm(embedding).item()),
            "post_attention_residual_norm": float(torch.linalg.vector_norm(post_attention_residual).item()),
            "moe_input_norm": float(torch.linalg.vector_norm(moe_input).item()),
            "moe_input_sha256_fp32": hashlib.sha256(
                moe_input.detach().cpu().numpy().astype("<f4", copy=False).tobytes()
            ).hexdigest(),
        },
        "router": {
            "tensor_name": "model.layers.0.mlp.gate.weight",
            "selected_expert_ids": expert_ids,
            "selected_weights": route.tolist(),
            "router_logits_finite": bool(torch.isfinite(router_logits).all()),
        },
        "selected_tensor_count": len(tensor_records),
        "selected_tensor_payload_bytes": payload_bytes,
        "selected_tensor_payload_mib": round(payload_bytes / 1024**2, 4),
        "unique_safetensors_shards": sorted(header_cache),
        "full_embedding_matrix_downloaded": False,
        "full_checkpoint_downloaded": False,
        "projection_reference": "real Qwen3 BF16 tensors converted to FP32 for CPU arithmetic",
        "moe_output_metrics": {
            "signed_int4": output_metrics(moe_reference, moe_int4),
            "rank32_expert_local_hybrid": output_metrics(moe_reference, moe_hybrid),
        },
        "decoder_block_output_metrics": {
            "signed_int4": output_metrics(block_reference, block_int4),
            "rank32_expert_local_hybrid": output_metrics(block_reference, block_hybrid),
        },
        "storage": {
            "selected_expert_dense_bf16_bytes": dense_bf16_bytes,
            "signed_int4_bytes": int4_bytes,
            "signed_int4_ratio_vs_bf16": dense_bf16_bytes / max(1, int4_bytes),
            "rank32_hybrid_bytes": hybrid_bytes,
            "rank32_hybrid_ratio_vs_bf16": dense_bf16_bytes / max(1, hybrid_bytes),
            "rank32_hybrid_modes": hybrid_modes,
        },
        "timings_seconds": {
            "rank32_hybrid_decomposition_and_forward": hybrid_seconds,
            "note": "CPU reference diagnostic timing, not a throughput benchmark",
        },
        "scope": "one BOS token, one real Qwen3 layer-0 attention+MoE forward; not full prompt prefill or generation",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--token-id", type=int, default=None)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        repo_root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo_root / "experiments" / "moe_expert_v1"))
        report = run_layer0_forward(
            repo_id=args.repo_id,
            revision=args.revision,
            token_id=args.token_id,
            rank=args.rank,
        )
    except (CheckpointMetadataError, RuntimeError, ValueError) as exc:
        print(f"Qwen3 layer-0 real activation test failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
