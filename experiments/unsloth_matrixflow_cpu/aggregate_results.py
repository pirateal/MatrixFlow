#!/usr/bin/env python3
"""Aggregate the eight independent MatrixFlow CPU training jobs."""
import json
import statistics
import sys
from pathlib import Path


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    files = sorted(folder.glob("result-*.json"))
    if len(files) != 8:
        raise SystemExit(f"expected 8 worker result files, found {len(files)}")
    results = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    ids = sorted(item["worker_id"] for item in results)
    if ids != list(range(8)):
        raise SystemExit(f"worker coverage mismatch: {ids}")
    if any(item["validation"] != "pass" for item in results):
        raise SystemExit("one or more worker validations failed")
    summary = {
        "status": "pass",
        "workers": len(results),
        "worker_ids": ids,
        "median_training_seconds": statistics.median(x["train_seconds"] for x in results),
        "best_fp32_mse": min(x["test_mse_fp32"] for x in results),
        "best_lattice16_mse": min(x["test_mse_lattice16"] for x in results),
        "results": results,
        "interpretation": (
            "Eight independent CPU experiments completed. This is not synchronized "
            "multi-node training. The 16-level lattice is affine 4-bit quantization, "
            "not IEEE FP4; payload estimates exclude scale metadata and container overhead."
        ),
    }
    out = folder / "summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
