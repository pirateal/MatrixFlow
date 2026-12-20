"""Analyse a complete expert bank from one OLMoE layer on CPU.

Only the safetensors shards containing the requested projection tensors are
downloaded. Run one projection at a time to bound host memory use.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch

from matrixflow_moe_lattice import decompose_expert_bank, multi_expert_storage_report

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def resolve_index(weights_dir: Path | None, hf_repo: str | None, revision: str):
    index_path = weights_dir / "model.safetensors.index.json" if weights_dir else None
    if index_path is not None and index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8")), index_path.parent
    if not hf_repo:
        raise FileNotFoundError(
            "No model.safetensors.index.json found. Set --weights-dir or --hf-repo."
        )
    from huggingface_hub import hf_hub_download
    downloaded = Path(hf_hub_download(
        repo_id=hf_repo,
        filename="model.safetensors.index.json",
        revision=revision,
    ))
    return json.loads(downloaded.read_text(encoding="utf-8")), downloaded.parent


def resolve_shard(name: str, snapshot_dir: Path, hf_repo: str | None, revision: str):
    local = snapshot_dir / name
    if local.exists():
        return local
    if not hf_repo:
        raise FileNotFoundError(f"Missing checkpoint shard: {local}")
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        repo_id=hf_repo, filename=name, revision=revision
    ))


def load_expert_bank(
    layer: int,
    projection: str,
    weights_dir: Path | None,
    hf_repo: str | None,
    revision: str,
    max_experts: int,
):
    if projection not in PROJECTIONS:
        raise ValueError(f"projection must be one of {PROJECTIONS}")
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("Install safetensors: python -m pip install safetensors") from exc
    index, snapshot_dir = resolve_index(weights_dir, hf_repo, revision)
    weight_map = index.get("weight_map", {})
    keys = {
        expert: f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"
        for expert in range(max_experts)
    }
    missing = [key for key in keys.values() if key not in weight_map]
    if missing:
        raise KeyError(
            f"{len(missing)} expert tensors were missing from the index; "
            f"first missing key: {missing[0]}"
        )

    shard_to_experts: dict[str, list[int]] = {}
    for expert, key in keys.items():
        shard_to_experts.setdefault(weight_map[key], []).append(expert)

    tensors = [None] * max_experts
    loaded_shards = []
    for shard_name, expert_ids in shard_to_experts.items():
        shard_path = resolve_shard(shard_name, snapshot_dir, hf_repo, revision)
        loaded_shards.append({
            "filename": shard_name,
            "size_bytes": shard_path.stat().st_size,
            "experts": expert_ids,
        })
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            for expert in expert_ids:
                key = keys[expert]
                if key not in available:
                    raise KeyError(f"Index points to {shard_name}, but {key} is absent")
                tensors[expert] = handle.get_tensor(key).contiguous()

    if any(tensor is None for tensor in tensors):
        raise RuntimeError("Not all requested expert tensors were loaded")
    shapes = {tuple(tensor.shape) for tensor in tensors}
    if len(shapes) != 1:
        raise ValueError(f"Expert projection shapes do not match: {shapes}")
    dtype_names = sorted({str(tensor.dtype) for tensor in tensors})
    bank = torch.stack([tensor.to(torch.float32) for tensor in tensors], dim=0)
    return bank, {
        "loaded_shards": loaded_shards,
        "source_dtypes": dtype_names,
        "source_bytes": sum(t.numel() * t.element_size() for t in tensors),
        "fp32_analysis_bytes": bank.numel() * bank.element_size(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--projection", choices=PROJECTIONS, default="gate_proj")
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--tile-out", type=int, default=64)
    parser.add_argument("--tile-in", type=int, default=128)
    parser.add_argument("--rank-out", type=int, default=8)
    parser.add_argument("--rank-in", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.layer < 0 or args.experts < 1 or args.threads < 1:
        parser.error("layer must be non-negative; experts and threads must be positive")
    if args.group_size <= 0 or args.group_size % 2:
        parser.error("--group-size must be a positive even integer")
    torch.set_num_threads(args.threads)

    load_start = time.perf_counter()
    bank, load_details = load_expert_bank(
        args.layer, args.projection, args.weights_dir,
        args.hf_repo, args.revision, args.experts,
    )
    load_ms = (time.perf_counter() - load_start) * 1000.0

    build_start = time.perf_counter()
    lattice = decompose_expert_bank(
        bank,
        tile_out=args.tile_out,
        tile_in=args.tile_in,
        rank_out=args.rank_out,
        rank_in=args.rank_in,
        alternating_passes=args.passes,
        residual_group_size=args.group_size,
    )
    build_ms = (time.perf_counter() - build_start) * 1000.0

    report = {
        "mode": "real_olmoe_expert_bank_cpu_analysis",
        "model_repo": args.hf_repo or str(args.weights_dir),
        "revision": args.revision,
        "layer": args.layer,
        "projection": args.projection,
        "experts_loaded": args.experts,
        "device": "CPU",
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "weight_shape_expert_out_in": list(bank.shape),
        "load_time_ms": load_ms,
        "decomposition_time_ms": build_ms,
        "load_details": load_details,
        "representation": multi_expert_storage_report(lattice),
        "notes": [
            "This measures one complete expert bank and one projection only.",
            "No activations, router selections, or end-to-end language-model outputs are evaluated.",
            "A high base error means the shared-expert base is not sufficient; the selected residual or INT4 fallback must be considered.",
            "A dense residual correction can eliminate much of the theoretical compute advantage.",
        ],
    }
    rendered = json.dumps(report, indent=2, default=str)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Report written to: {args.output}")


if __name__ == "__main__":
    main()
