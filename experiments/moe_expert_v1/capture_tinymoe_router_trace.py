"""Capture routed TinyMoE inputs and expert-specific w2 projection inputs.

The trace preserves the shared MoE input plus the actual gated intermediate
entering every expert's w2 projection. Each w2 row is linked to its expert,
source token, prompt, top-k slot and normalized router weight. Multiple layers
can be instrumented in one model forward pass.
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
    "A wind turbine converts moving air into mechanical rotation and electrical power.",
    "The city council approved a new plan for buses, cycleways, and pedestrian crossings.",
    "A programmer traces a memory error by comparing the expected and actual state.",
    "The library lends books, magazines, recorded lectures, and digital media.",
    "A network router forwards packets according to its routing table.",
    "The mountain trail crosses a forest before reaching a high alpine lake.",
    "The photographer adjusted exposure, focus, and white balance for the scene.",
    "A spacecraft sends telemetry to ground stations through a radio link.",
    "A business forecasts demand using historical sales and seasonal patterns.",
    "The orchestra rehearsed the final movement before the evening concert.",
    "An industrial controller monitors pressure, flow, vibration, and temperature.",
    "The software update fixes a bug in file handling and improves compatibility.",
    "A seed germinates when moisture, oxygen, and temperature are suitable.",
    "The historian compared several primary sources before writing the account.",
    "A battery stores energy chemically and releases it through an electrical circuit.",
    "The bridge design was checked for wind loads, vibration, and material fatigue.",
    "A search engine ranks documents using relevance signals and link information.",
    "The train slowed as it approached the station platform.",
    "A data scientist compared the forecast with measurements from the field.",
    "The telescope collected faint light from a distant galaxy.",
    "A cooking timer alerts the chef when the bread has finished baking.",
    "The warehouse robot moves packages between shelves and conveyor belts.",
    "A compiler can optimize loops while preserving the program's defined behavior.",
    "The river level rose after several days of heavy rainfall.",
    "The laboratory repeated the experiment to check whether the result was stable.",
    "A satellite image helps researchers estimate changes in vegetation cover.",
    "The mechanic inspected the fuel system, cooling circuit, and drive belts.",
    "The university published lecture notes and datasets for an open course.",
    "A secure protocol authenticates both endpoints before exchanging private data.",
    "The weather station records rainfall, wind speed, humidity, and air pressure.",
    "A small business tracks invoices, inventory, payroll, and customer orders.",
    "The scientist compared alternative models using a separate validation dataset.",
]


def _trace_paths(base_path: Path, layer_ids: list[int]) -> dict[int, Path]:
    if len(layer_ids) == 1:
        return {layer_ids[0]: base_path}
    return {
        layer_id: base_path.with_name(
            f"{base_path.stem}_layer{layer_id}{base_path.suffix}"
        )
        for layer_id in layer_ids
    }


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
    layer_ids = sorted(set(args.layers if args.layers else [args.layer]))
    if not layer_ids:
        raise ValueError("at least one layer must be selected")
    for layer_id in layer_ids:
        if layer_id < 0 or layer_id >= len(layers):
            raise ValueError(
                f"layer {layer_id} outside model with {len(layers)} layers"
            )

    num_experts = int(model.config.num_local_experts)
    top_k = int(model.config.num_experts_per_tok)
    if not 1 <= top_k <= num_experts:
        raise RuntimeError("invalid top-k/expert configuration")

    captured_inputs_by_layer = {layer_id: [] for layer_id in layer_ids}
    captured_w2_by_layer = {
        layer_id: [[] for _ in range(num_experts)] for layer_id in layer_ids
    }
    hooks = []

    for layer_id in layer_ids:
        moe = layers[layer_id].block_sparse_moe

        def moe_pre_hook(_module, inputs, selected_layer=layer_id):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise RuntimeError(
                    f"layer {selected_layer} MoE pre-hook did not receive a tensor"
                )
            captured_inputs_by_layer[selected_layer].append(
                inputs[0].detach().cpu()
            )

        hooks.append(moe.register_forward_pre_hook(moe_pre_hook))
        if len(moe.experts) != num_experts:
            raise RuntimeError(
                f"layer {layer_id} exposes {len(moe.experts)} experts but config "
                f"declares {num_experts}"
            )

        for expert_id, expert in enumerate(moe.experts):
            projection = getattr(expert, "w2", None)
            if projection is None or not hasattr(
                projection, "register_forward_pre_hook"
            ):
                raise RuntimeError(
                    f"layer {layer_id} expert {expert_id} has no hookable w2"
                )

            def w2_pre_hook(
                _module, inputs, selected_layer=layer_id,
                selected_expert=expert_id
            ):
                if not inputs or not torch.is_tensor(inputs[0]):
                    raise RuntimeError(
                        f"layer {selected_layer} expert {selected_expert} "
                        "w2 pre-hook did not receive a tensor"
                    )
                value = inputs[0].detach().to(
                    device="cpu", dtype=torch.float32
                )
                if value.ndim == 1:
                    value = value.unsqueeze(0)
                elif value.ndim != 2:
                    value = value.reshape(-1, value.shape[-1])
                captured_w2_by_layer[selected_layer][selected_expert].append(
                    value.contiguous()
                )

            hooks.append(projection.register_forward_pre_hook(w2_pre_hook))

    layer_data = {
        layer_id: {
            "x": [],
            "expert_indices": [],
            "routing_weights": [],
            "prompt_ids": [],
            "w2_activations": [],
            "w2_expert_ids": [],
            "w2_token_ids": [],
            "w2_prompt_ids": [],
            "w2_top_k_slots": [],
            "w2_routing_weights": [],
        }
        for layer_id in layer_ids
    }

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
            for layer_id in layer_ids:
                captured_inputs_by_layer[layer_id].clear()
                for rows in captured_w2_by_layer[layer_id]:
                    rows.clear()

            with torch.inference_mode():
                output = model(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    output_router_logits=True,
                    return_dict=True,
                    use_cache=False,
                )

            mask = encoded["attention_mask"].bool()
            batch, seq = mask.shape
            prompt_grid = (
                torch.arange(
                    start, start + len(batch_text), dtype=torch.long
                )
                .unsqueeze(1)
                .expand(batch, seq)
            )
            valid_count = int(mask.sum().item())
            token_ids = torch.arange(
                token_offset, token_offset + valid_count, dtype=torch.long
            )
            token_offset += valid_count

            if len(output.router_logits) <= max(layer_ids):
                raise RuntimeError("model output lacks router logits for selected layer")

            for layer_id in layer_ids:
                if len(captured_inputs_by_layer[layer_id]) != 1:
                    raise RuntimeError(
                        f"expected one layer {layer_id} MoE pre-hook call, "
                        f"observed {len(captured_inputs_by_layer[layer_id])}"
                    )
                hidden = captured_inputs_by_layer[layer_id][0]
                if hidden.ndim != 3 or tuple(hidden.shape[:2]) != tuple(mask.shape):
                    raise RuntimeError(
                        f"layer {layer_id} MoE input has unexpected shape {tuple(hidden.shape)}"
                    )

                router_logits = output.router_logits[layer_id]
                router_logits = router_logits.reshape(batch, seq, -1).float()
                probabilities = torch.softmax(router_logits, dim=-1)
                routing_weights, expert_indices = torch.topk(
                    probabilities, k=top_k, dim=-1
                )
                routing_weights = routing_weights / routing_weights.sum(
                    dim=-1, keepdim=True
                ).clamp_min(1e-12)

                hidden_valid = hidden[mask]
                indices_valid = expert_indices[mask]
                weights_valid = routing_weights[mask]
                prompt_ids = prompt_grid[mask]

                # Mixtral dispatches padded positions too. Validate every w2
                # hook row in slot-major/token-major order; padding receives
                # token ID -1 and is filtered only after alignment is checked.
                full_indices = expert_indices.reshape(batch * seq, -1)
                full_weights = routing_weights.reshape(batch * seq, -1)
                full_prompt_ids = prompt_grid.reshape(-1)
                full_token_ids = torch.full(
                    (batch * seq,), -1, dtype=torch.long
                )
                full_token_ids[mask.reshape(-1)] = token_ids

                aligned_w2 = align_expert_w2_capture(
                    full_indices,
                    full_weights,
                    full_prompt_ids,
                    full_token_ids,
                    captured_w2_by_layer[layer_id],
                    intermediate_size=int(model.config.intermediate_size),
                )
                expected_assignments = valid_count * top_k
                if aligned_w2["activations"].shape[0] != expected_assignments:
                    raise RuntimeError(
                        f"layer {layer_id}: expected {expected_assignments} valid w2 "
                        f"assignments, captured {aligned_w2['activations'].shape[0]}"
                    )

                data = layer_data[layer_id]
                data["x"].append(hidden_valid)
                data["expert_indices"].append(indices_valid)
                data["routing_weights"].append(weights_valid)
                data["prompt_ids"].append(prompt_ids)
                data["w2_activations"].append(aligned_w2["activations"])
                data["w2_expert_ids"].append(aligned_w2["expert_ids"])
                data["w2_token_ids"].append(aligned_w2["token_ids"])
                data["w2_prompt_ids"].append(aligned_w2["prompt_ids"])
                data["w2_top_k_slots"].append(aligned_w2["top_k_slots"])
                data["w2_routing_weights"].append(aligned_w2["routing_weights"])
    finally:
        for hook in hooks:
            hook.remove()

    base_path = Path(args.output)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    output_paths = _trace_paths(base_path, layer_ids)
    rendered_summaries = []

    for layer_id in layer_ids:
        data = layer_data[layer_id]
        arrays = {
            key: torch.cat(values, dim=0).numpy()
            for key, values in data.items()
        }
        arrays["activations"] = arrays["x"].astype(np.float32)
        del arrays["x"]
        for key in ("expert_indices", "w2_expert_ids", "w2_token_ids",
                    "w2_prompt_ids", "w2_top_k_slots", "prompt_ids"):
            arrays[key] = arrays[key].astype(np.int64)
        for key in ("routing_weights", "w2_routing_weights",
                    "w2_activations"):
            arrays[key] = arrays[key].astype(np.float32)

        output_path = output_paths[layer_id]
        np.savez_compressed(output_path, **arrays)
        expert_assignment_counts = np.bincount(
            arrays["expert_indices"].reshape(-1), minlength=num_experts
        ).tolist()
        w2_expert_counts = np.bincount(
            arrays["w2_expert_ids"], minlength=num_experts
        ).tolist()
        if w2_expert_counts != expert_assignment_counts:
            raise RuntimeError(
                f"layer {layer_id}: w2 expert assignment counts differ from router counts"
            )

        summary = {
            "trace_schema_version": 2,
            "model": "FlameF0X/TinyMoE-100m-2x8-retrained",
            "layer": layer_id,
            "valid_tokens": int(arrays["activations"].shape[0]),
            "hidden_size": int(arrays["activations"].shape[1]),
            "top_k": int(arrays["expert_indices"].shape[1]),
            "expert_token_assignments": expert_assignment_counts,
            "mean_router_weight_by_slot": arrays["routing_weights"].mean(axis=0).tolist(),
            "prompt_count": len(prompts),
            "prompt_token_counts": np.bincount(
                arrays["prompt_ids"], minlength=len(prompts)
            ).tolist(),
            "max_length": args.max_length,
            "w2_activation_shape": list(arrays["w2_activations"].shape),
            "w2_intermediate_size": int(arrays["w2_activations"].shape[1]),
            "w2_expert_assignment_counts": w2_expert_counts,
            "w2_mean_router_weight": float(arrays["w2_routing_weights"].mean()),
            "activation_source": "actual pretrained MixtralForCausalLM forward pass",
            "w2_activation_source": "pre-hook on each selected expert's w2 projection input",
            "w2_alignment": (
                "Mixtral slot-major then token-major dispatch; padded rows "
                "count-validated and removed from saved valid-token trace"
            ),
            "routing_source": (
                "actual layer router logits; softmax, top-k, then top-k renormalization"
            ),
            "limitations": (
                "Small fixed prompt probe; not a representative evaluation corpus "
                "or task-quality test."
            ),
            "npz": str(output_path),
        }
        summary_path = output_path.with_suffix(".json")
        summary["npz_sha256"] = hashlib.sha256(
            output_path.read_bytes()
        ).hexdigest()
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        rendered_summaries.append(summary)

    print(json.dumps(rendered_summaries, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--prompts", type=int, default=len(DEFAULT_PROMPTS))
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="tinymoe_w2_activation_trace.npz")
    args = parser.parse_args()
    if not 1 <= args.prompts <= len(DEFAULT_PROMPTS):
        parser.error(f"--prompts must be between 1 and {len(DEFAULT_PROMPTS)}")
    if min(args.max_length, args.batch_size, args.threads) < 1:
        parser.error("max-length, batch-size and threads must be positive")
    if args.layers is not None and (
        len(args.layers) == 0 or len(set(args.layers)) != len(args.layers)
    ):
        parser.error("--layers must contain unique layer IDs")
    capture(args)


if __name__ == "__main__":
    main()
