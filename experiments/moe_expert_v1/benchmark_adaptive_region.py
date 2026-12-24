"""Small reproducible CPU tournament for the ARE reference selector."""
import argparse
import json
from pathlib import Path

import numpy as np

from matrixflow_adaptive_region import RegionDescriptor, evaluate_region


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="adaptive_region_cpu_report.json")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1, help="Reserved for consistent runner configuration.")
    args = parser.parse_args()
    rng = np.random.default_rng(20261224)
    results = []
    for name, shape, rank in (("structured_region", (128, 192), 8),
                              ("unstructured_region", (128, 192), None)):
        if rank is None:
            w = rng.normal(size=shape).astype(np.float32)
        else:
            w = (rng.normal(size=(shape[0], rank)) @
                 rng.normal(size=(rank, shape[1]))).astype(np.float32)
            w += 0.0001 * rng.normal(size=shape).astype(np.float32)
        # A single region can need different plans for token decode and prompt
        # prefill. Benchmark multiple batch profiles rather than assuming one.
        for batch_size in (1, 8, 32, 128):
            x = rng.normal(size=(batch_size, shape[1])).astype(np.float32)
            profile = "decode_batch_1" if batch_size == 1 else f"prefill_batch_{batch_size}"
            descriptor = RegionDescriptor(
                name=f"{name}_{profile}", shape=shape,
                error_budget=0.02 if rank is None else 0.005,
                calibration_profile=f"seeded_synthetic_{profile}",
                batch_size=batch_size)
            results.append(evaluate_region(descriptor, w, x,
                                           svd_ranks=(4, 8, 16, 32),
                                           warmup=args.warmup, repeats=args.repeats))
    report = {
        "experiment": "MatrixFlow Adaptive Region Execution CPU candidate tournament",
        "seed": 20261224,
        "device": "CPU",
        "threads_argument": args.threads,
        "results": results,
        "limitations": [
            "Synthetic matrices and seeded probe activations only; no pretrained checkpoint.",
            "Dense FP32, row-wise INT4 reference, and truncated SVD are the initial candidate set.",
            "Python/NumPy CPU timings are environment-specific and do not predict CUDA speed.",
            "The SVD fit is offline preparation; its fitting time is not included in per-call latency.",
            "Each batch-size profile is selected independently; the profile inputs are synthetic, not captured model activations.",
            "This prototype selects one plan per supplied region and does not yet trace a complete model graph."
        ]
    }
    path = Path(args.output)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for result in results:
        selected = result["selected"]
        print(result["region"]["name"], result["selection_status"],
              None if selected is None else selected["name"])
    print("report:", path)


if __name__ == "__main__":
    main()
