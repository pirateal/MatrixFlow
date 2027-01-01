#!/usr/bin/env python3
"""One-image Stable Diffusion GPU smoke test for a trusted Hypercloud GPU node."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path


DEFAULT_PROMPT = (
    "A mathematically intricate Mandelbrot and Julia-inspired fractal universe, "
    "recursive spiral filaments, nested self-similar geometry, luminous cobalt "
    "blue, violet and molten gold, ultra-fine detail, deep black negative space, "
    "precise mathematical structure, no text, no typography"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="segmind/tiny-sd")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output", default="stable-diffusion-smoke.png")
    parser.add_argument("--report", default="stable-diffusion-smoke.json")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--allow-cpu", action="store_true",
                        help="permit a slow CPU smoke test instead of requiring CUDA")
    args = parser.parse_args()
    if args.steps < 1 or args.steps > 20:
        parser.error("--steps must be in 1..20")
    if args.size < 256 or args.size > 768 or args.size % 8:
        parser.error("--size must be a multiple of 8 in 256..768")

    import torch
    from diffusers import DiffusionPipeline

    cuda_available = torch.cuda.is_available()
    if not cuda_available and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable; this smoke test requires a GPU runner")
    device = "cuda" if cuda_available else "cpu"
    dtype = torch.float16 if cuda_available else torch.float32
    gpu = None
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        gpu = {
            "name": props.name,
            "total_memory_bytes": props.total_memory,
            "capability": list(torch.cuda.get_device_capability(0)),
        }
        torch.backends.cuda.matmul.allow_tf32 = True

    started = time.perf_counter()
    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe = pipe.to(device)
    if cuda_available:
        pipe.enable_attention_slicing()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    result = pipe(
        args.prompt,
        height=args.size,
        width=args.size,
        num_inference_steps=args.steps,
        generator=generator,
    )
    image = result.images[0]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")
    elapsed = time.perf_counter() - started
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    report = {
        "schema_version": 1,
        "model": args.model,
        "prompt": args.prompt,
        "seed": args.seed,
        "steps": args.steps,
        "width": image.width,
        "height": image.height,
        "device": device,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": gpu,
        "python": platform.python_version(),
        "generation_seconds": round(elapsed, 6),
        "png_bytes": output.stat().st_size,
        "png_sha256": digest,
        "image_path": str(output),
        "success": True,
    }
    Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
    print("MATRIXFLOW_STABLE_DIFFUSION_RESULT " + json.dumps(report, sort_keys=True),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
