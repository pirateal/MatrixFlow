"""Capture routed TinyMoE inputs plus expert-specific w2 projection inputs.

The trace keeps the common MoE input used by w1/w3 and separately records
the actual gated intermediate entering each expert's w2 projection. Assignment
metadata links each w2 activation to its expert, source token, prompt, top-k
slot and normalized router weight. This is an instrumentation probe, not a
benchmark corpus or task-quality evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tinymoe_w2_trace import align_expert_w2_capture


DEFAULT_PROMPTS = [
    "Wikipedia is a free encyclopedia that anyone can edit.",
    "A small computer can process matrices using parallel arithmetic.",
    "The weather changed quickly as clouds moved across the mountains.",
    "In mathematics, a tensor is a multidimensional array of numbers.",
    "Neural networks learn patterns by adjusting their parameters.",
    "A river flows through the valley and eventually reaches the ocean.",
    "The history of computing includes mechanical, electronic, and optical machines.",
    "A mixture of experts model routes each token to a small subset of networks.",
    "Energy efficiency matters when designing processors for edge devices.",
    "The scientific method compares predictions with carefully measured results.",
    "A compiler transforms a program into instructions that a processor can execute.",
    "Music, language, and images can all be represented as structured data.",
    "A database index helps a query locate records without scanning every row.",
    "The engineer measured voltage, current, resistance, and temperature.",
    "A spacecraft uses sensors to estimate its position and orientation.",
    "The recipe combines flour, water, yeast, salt, and olive oil.",
    "The football team changed its formation after studying the opponent.",
    "A medical laboratory compares samples with calibrated reference material.",
    "The novel describes a family moving between several countries.",
    "An operating system schedules processes and manages virtual memory.",
    "A camera converts incoming light into digital image measurements.",
    "The ocean contains complex currents that influence regional climate.",
    "A railway signal coordinates trains so that they can share a track safely.",
    "The market price changed after investors reviewed the company's earnings.",
    "A chemical reaction can release heat or absorb energy from its surroundings.",
    "The student solved a geometry problem using angles and parallel lines.",
    "An electrical grid balances generation, storage, and consumer demand.",
    "The museum catalogues paintings, sculptures, textiles, and historical documents.",
    "A robot follows a path while avoiding obstacles detected by its sensors.",
    "The farmer rotates crops to maintain soil quality and reduce pests.",
    "A legal contract defines responsibilities, deadlines, and remedies for disputes.",
    "The astronomer compares telescope observations with predictions from a model.",
]


def capture(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    model_dir = str(Path(args.model_dir))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    model.config.output_router_logits = True
    layers = model.model.layers
    if args.layer < 0 or args.layer >= len(layers):
        raise ValueError(f"layer {args.layer} outside model with {len(layers)} layers")
    moe = layers[args.layer].block_sparse_moe
    num_experts = int(model.config.num_local_experts)
    if len(moe.experts) != num_experts:
        raise RuntimeError(
            f"MoE exposes {len(moe.experts)} expert modules but config declares {num_experts}"
        )

    captured_inputs = []
    captured_w2_by_expert = [[] for _ in range(num_experts)]

    def moe_pre_hook(_module, inputs):
        if not inputs or not torch.is_tensor(inputs[0]):
            raise RuntimeError("MoE pre-hook did not receive a tensor input")
        captured_inputs.append(inputs[0].detach().cpu())

    moe_handle = moe.register_forward_pre_hook(moe_pre_hook)
    w2_handles = []

    for expert_id, expert in enumerate(moe.experts):
        projection = getattr(expert, "w2", None)
        if projection is None or not hasattr(projection, "register_forward_pre_hook"):
            moe_handle.remove()
            raise RuntimeError(f"expert {expert_id} does not expose a hookable w2 projection")

        def w2_pre_hook(_module, inputs, selected_expert=expert_id):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(f"expert {selected_expert} w2 pre-hook did not receive a tensor")
            value = inputs[0].detach().to(device="cpu", dtype=torch.float32)
            if value.ndim == 1:
                value = value.unsqueeze(0)
            elif value.ndim != 2:
                value = value.reshape(-1, value.shape[-1])
            captured_w2_by_expert[selected_expert].append(value.contiguous())

        w2_handles.append(projection.register_forward_pre_hook(w2_pre_hook))

    all_x, all_indices, all_weights, all_prompt_ids = [], [], [], []
    all_w2, all_w2_experts, all_w2_tokens = [], [], []
    all_w2_prompts, all_w2_slots, all_w2_weights = [], [], []
    prompts = DEFAULT_PROMPTS[:args.prompts]
    token_offset = 0
    try:
        for start in range(0, len(prompts), args.batch_size):
            batch_text = prompts[start:start + args.batch_size]
            encoded = tokenizer(
                batch_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            )
            captured_inputs.clear()
            for rows in captured_w2_by_expert:
                rows.clear()

            with torch.inference_mode():
                output = model(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    output_router_logits=True,
                    return_dict=True,
                    use_cache=False,
                )
            if len(captured_inputs) != 1:
                raise RuntimeError(f"expected one MoE input-hook call, observed {len(captured_inputs)}")

            hidden = captured_inputs[0]
            router_logits = output.router_logits[args.layer]
            batch, seq, _ = hidden.shape
            router_logits = router_logits.reshape(batch, seq, -1).float()
            probs = torch.softmax(router_logits, dim=-1)
            weights, indices = torch.topk(
                probs, k=model.config.num_experts_per_tok, dim=-1
            )
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            mask = encoded["attention_mask"].bool()

            hidden_valid = hidden[mask]
            indices_valid = indices[mask]
            weights_valid = weights[mask]
            valid_count = int(hidden_valid.shape[0])
            prompt_grid = (
                torch.arange(start, start + len(batch_text), dtype=torch.long)
                .unsqueeze(1)
                .expand(batch, seq)
            )
            prompt_ids = prompt_grid[mask]
            token_ids = torch.arange(
                token_offset, token_offset + valid_count, dtype=torch.long
            )

            # Mixtral dispatches padded positions through experts too.
            # Pass every flattened position to validate each w2 hook row,
            # then use -1 token IDs so padding is discarded after alignment.
            full_indices = indices.reshape(batch * seq, -1)
            full_weights = weights.reshape(batch * seq, -1)
            full_prompt_ids = prompt_grid.reshape(-1)
            full_token_ids = torch.full((batch * seq,), -1, dtype=torch.long)
            full_token_ids[mask.reshape(-1)] = token_ids
            aligned_w2 = align_expert_w2_capture(
                full_indices,
                full_weights,
                full_prompt_ids,
                full_token_ids,
                captured_w2_by_expert,
                intermediate_size=int(model.config.intermediate_size),
            )
            expected_assignments = valid_count * int(model.config.num_experts_per_tok)
            if aligned_w2["activations"].shape[0] != expected_assignments:
                raise RuntimeError(
                    f"expected {expected_assignments} w2 assignments, "
                    f"captured {aligned_w2['activations'].shape[0]}"
                )

            all_x.append(hidden_valid)
            all_indices.append(indices_valid)
            all_weights.append(weights_valid)
            all_prompt_ids.append(prompt_ids)
            all_w2.append(aligned_w2["activations"])
            all_w2_experts.append(aligned_w2["expert_ids"])
            all_w2_tokens.append(aligned_w2["token_ids"])
            all_w2_prompts.append(aligned_w2["prompt_ids"])
            all_w2_slots.append(aligned_w2["top_k_slots"])
            all_w2_weights.append(aligned_w2["routing_weights"])
            token_offset += valid_count
    finally:
        moe_handle.remove()
        for handle in w2_handles:
            handle.remove()

    x = torch.cat(all_x, dim=0).numpy().astype(np.float32)
    expert_indices = torch.cat(all_indices, dim=0).numpy().astype(np.int64)
    routing_weights = torch.cat(all_weights, dim=0).numpy().astype(np.float32)
    prompt_ids = torch.cat(all_prompt_ids, dim=0).numpy().astype(np.int64)
    w2_activations = torch.cat(all_w2, dim=0).numpy().astype(np.float32)
    w2_expert_ids = torch.cat(all_w2_experts, dim=0).numpy().astype(np.int64)
    w2_token_ids = torch.cat(all_w2_tokens, dim=0).numpy().astype(np.int64)
    w2_prompt_ids = torch.cat(all_w2_prompts, dim=0).numpy().astype(np.int64)
    w2_top_k_slots = torch.cat(all_w2_slots, dim=0).numpy().astype(np.int64)
    w2_routing_weights = torch.cat(all_w2_weights, dim=0).numpy().astype(np.float32)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        activations=x,
        expert_indices=expert_indices,
        routing_weights=routing_weights,
        prompt_ids=prompt_ids,
        w2_activations=w2_activations,
        w2_expert_ids=w2_expert_ids,
        w2_token_ids=w2_token_ids,
        w2_prompt_ids=w2_prompt_ids,
        w2_top_k_slots=w2_top_k_slots,
        w2_routing_weights=w2_routing_weights,
    )
    expert_assignment_counts = np.bincount(
        expert_indices.reshape(-1), minlength=num_experts
    ).tolist()
    w2_expert_counts = np.bincount(w2_expert_ids, minlength=num_experts).tolist()
    if w2_expert_counts != expert_assignment_counts:
        raise RuntimeError("w2 expert assignment counts do not match router indices")

    summary = {
        "trace_schema_version": 2,
        "model": "FlameF0X/TinyMoE-100m-2x8-retrained",
        "layer": args.layer,
        "valid_tokens": int(x.shape[0]),
        "hidden_size": int(x.shape[1]),
        "top_k": int(expert_indices.shape[1]),
        "expert_token_assignments": expert_assignment_counts,
        "mean_router_weight_by_slot": routing_weights.mean(axis=0).tolist(),
        "prompt_count": len(prompts),
        "prompt_token_counts": np.bincount(prompt_ids, minlength=len(prompts)).tolist(),
        "max_length": args.max_length,
        "w2_activation_shape": list(w2_activations.shape),
        "w2_intermediate_size": int(w2_activations.shape[1]),
        "w2_expert_assignment_counts": w2_expert_counts,
        "w2_mean_router_weight": float(w2_routing_weights.mean()),
        "activation_source": "actual pretrained MixtralForCausalLM forward pass",
        "w2_activation_source": "pre-hook on each selected expert's w2 projection input (gated intermediate)",
        "w2_alignment": "per-expert hook rows checked against router top-k dispatch order and linked to token/prompt/slot/weight",
        "routing_source": "actual layer router logits; softmax, top-k, then top-k renormalization",
        "limitations": "Small fixed-prompt probe; not a representative evaluation corpus or task-quality test.",
        "npz": str(output_path),
    }
    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["npz_sha256"] = hashlib.sha256(output_path.read_bytes()).hexdigest()
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--prompts", type=int, default=len(DEFAULT_PROMPTS))
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="tinymoe_layer0_router_trace.npz")
    args = parser.parse_args()
    if not 1 <= args.prompts <= len(DEFAULT_PROMPTS):
        parser.error(f"--prompts must be between 1 and len(DEFAULT_PROMPTS)")
    if min(args.max_length, args.batch_size, args.threads) < 1:
        parser.error("max-length, batch-size and threads must be positive")
    capture(args)


if __name__ == "__main__":
    main()
