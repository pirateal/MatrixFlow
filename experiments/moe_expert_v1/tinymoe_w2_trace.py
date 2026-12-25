"""Alignment helpers for expert-specific TinyMoE activations."""
from __future__ import annotations

from typing import Sequence

import torch


def align_expert_w2_capture(
    expert_indices: torch.Tensor,
    routing_weights: torch.Tensor,
    prompt_ids: torch.Tensor,
    token_ids: torch.Tensor,
    captured_by_expert: Sequence[Sequence[torch.Tensor]],
    *,
    intermediate_size: int,
) -> dict[str, torch.Tensor]:
    """Flatten per-expert w2 hook outputs with exact routing metadata. Mixtral dispatches rows in top-k slot order, then token order."""
    indices = torch.as_tensor(expert_indices, dtype=torch.long, device="cpu")
    weights = torch.as_tensor(routing_weights, dtype=torch.float32, device="cpu")
    prompts = torch.as_tensor(prompt_ids, dtype=torch.long, device="cpu")
    tokens = torch.as_tensor(token_ids, dtype=torch.long, device="cpu")

    if indices.ndim != 2 or indices.shape[0] == 0 or indices.shape[1] == 0:
        raise ValueError("expert_indices must have shape [nonempty_tokens, top_k]")
    if weights.shape != indices.shape:
        raise ValueError("routing_weights must match expert_indices")
    if prompts.shape != (indices.shape[0],) or tokens.shape != (indices.shape[0],):
        raise ValueError("prompt_ids and token_ids must have one value per token")
    if len(captured_by_expert) == 0:
        raise ValueError("captured_by_expert must contain at least one expert")
    if intermediate_size <= 0:
        raise ValueError("intermediate_size must be positive")
    if torch.any(indices < 0) or torch.any(indices >= len(captured_by_expert)):
        raise ValueError("expert index is outside captured_by_expert")
    if torch.any(tokens < -1):
        raise ValueError("token_ids may use only -1 as the padding sentinel")
    if not torch.isfinite(weights).all() or torch.any(weights < 0):
        raise ValueError("routing weights must be finite and non-negative")

    activation_parts = []
    expert_parts = []
    token_parts = []
    prompt_parts = []
    slot_parts = []
    weight_parts = []

    for expert_id, chunks in enumerate(captured_by_expert):
        slots, token_rows = torch.where(indices.transpose(0, 1) == expert_id)
        expected_rows = int(token_rows.numel())
        if chunks:
            normalized = []
            for chunk in chunks:
                value = torch.as_tensor(chunk, dtype=torch.float32, device="cpu")
                if value.ndim != 2 or value.shape[1] != intermediate_size:
                    raise ValueError(
                        f"expert {expert_id} w2 capture must have shape [rows, {intermediate_size}]"
                    )
                normalized.append(value.contiguous())
            actual = torch.cat(normalized, dim=0)
        else:
            actual = torch.empty((0, intermediate_size), dtype=torch.float32)

        if actual.shape[0] != expected_rows:
            raise ValueError(
                f"expert {expert_id} captured {actual.shape[0]} w2 rows, "
                f"but router dispatched {expected_rows} assignments"
            )
        if expected_rows == 0:
            continue

        activation_parts.append(actual)
        expert_parts.append(torch.full((expected_rows,), expert_id, dtype=torch.long))
        token_parts.append(tokens[token_rows])
        prompt_parts.append(prompts[token_rows])
        slot_parts.append(slots.to(torch.long))
        weight_parts.append(weights[token_rows, slots])

    if activation_parts:
        activations = torch.cat(activation_parts, dim=0)
        expert_ids = torch.cat(expert_parts)
        aligned_tokens = torch.cat(token_parts)
        aligned_prompts = torch.cat(prompt_parts)
        aligned_slots = torch.cat(slot_parts)
        aligned_weights = torch.cat(weight_parts)
    else:
        activations = torch.empty((0, intermediate_size), dtype=torch.float32)
        expert_ids = torch.empty((0,), dtype=torch.long)
        aligned_tokens = torch.empty((0,), dtype=torch.long)
        aligned_prompts = torch.empty((0,), dtype=torch.long)
        aligned_slots = torch.empty((0,), dtype=torch.long)
        aligned_weights = torch.empty((0,), dtype=torch.float32)

    # Mixtral routes padded positions through experts too. Validate all hook
    # rows above, then discard only the padding assignments from the output.
    keep = aligned_tokens >= 0
    activations = activations[keep]
    expert_ids = expert_ids[keep]
    aligned_tokens = aligned_tokens[keep]
    aligned_prompts = aligned_prompts[keep]
    aligned_slots = aligned_slots[keep]
    aligned_weights = aligned_weights[keep]

    return {
        "activations": activations,
        "expert_ids": expert_ids,
        "token_ids": aligned_tokens,
        "prompt_ids": aligned_prompts,
        "top_k_slots": aligned_slots,
        "routing_weights": aligned_weights,
    }
