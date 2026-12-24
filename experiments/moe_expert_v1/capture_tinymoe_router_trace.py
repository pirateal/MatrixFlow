"""Capture real layer inputs and router decisions from the public TinyMoE model.

The saved NPZ contains layer-0 MoE input activations and exact top-k router
choices/normalized weights computed from the model's router logits. This is
an instrumentation probe, not a benchmark dataset or task-quality evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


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
    captured_inputs = []

    def pre_hook(_module, inputs):
        captured_inputs.append(inputs[0].detach().cpu())

    handle = moe.register_forward_pre_hook(pre_hook)
    all_x, all_indices, all_weights, all_prompt_ids = [], [], [], []
    prompts = DEFAULT_PROMPTS[:args.prompts]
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
            with torch.inference_mode():
                output = model(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    output_router_logits=True,
                    return_dict=True,
                    use_cache=False,
                )
            if not captured_inputs:
                raise RuntimeError("MoE input hook did not fire")
            hidden = captured_inputs[0]
            router_logits = output.router_logits[args.layer]
            batch, seq, _ = hidden.shape
            router_logits = router_logits.reshape(batch, seq, -1).float()
            probs = torch.softmax(router_logits, dim=-1)
            weights, indices = torch.topk(probs, k=model.config.num_experts_per_tok, dim=-1)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            mask = encoded["attention_mask"].bool()
            all_x.append(hidden[mask])
            all_indices.append(indices[mask])
            all_weights.append(weights[mask])
            prompt_ids = torch.arange(start, start + len(batch_text)).unsqueeze(1).expand_as(mask)
            all_prompt_ids.append(prompt_ids[mask])
    finally:
        handle.remove()

    x = torch.cat(all_x, dim=0).numpy().astype(np.float32)
    expert_indices = torch.cat(all_indices, dim=0).numpy().astype(np.int64)
    routing_weights = torch.cat(all_weights, dim=0).numpy().astype(np.float32)
    prompt_ids = torch.cat(all_prompt_ids, dim=0).numpy().astype(np.int64)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        activations=x,
        expert_indices=expert_indices,
        routing_weights=routing_weights,
        prompt_ids=prompt_ids,
    )
    summary = {
        "model": "FlameF0X/TinyMoE-100m-2x8-retrained",
        "layer": args.layer,
        "valid_tokens": int(x.shape[0]),
        "hidden_size": int(x.shape[1]),
        "top_k": int(expert_indices.shape[1]),
        "expert_token_assignments": np.bincount(expert_indices.reshape(-1), minlength=model.config.num_local_experts).tolist(),
        "mean_router_weight_by_slot": routing_weights.mean(axis=0).tolist(),
        "prompt_count": len(prompts),
        "prompt_token_counts": np.bincount(prompt_ids, minlength=len(prompts)).tolist(),
        "max_length": args.max_length,
        "activation_source": "captured from the actual pretrained MixtralForCausalLM forward pass",
        "routing_source": "actual layer router logits; softmax, top-k, then top-k renormalization",
        "limitations": "Small fixed prompt probe; not a representative evaluation corpus or task-quality test.",
        "npz": str(output_path),
    }
    summary_path = output_path.with_suffix(".json")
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
        parser.error(f"--prompts must be between 1 and {len(DEFAULT_PROMPTS)}")
    if min(args.max_length, args.batch_size, args.threads) < 1:
        parser.error("max-length, batch-size and threads must be positive")
    capture(args)


if __name__ == "__main__":
    main()
