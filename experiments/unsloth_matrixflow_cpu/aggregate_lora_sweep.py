import json
import statistics
from pathlib import Path

paths = sorted(Path("results").rglob("*.json"))
if len(paths) != 8:
    raise SystemExit(f"Expected 8 worker results, found {len(paths)}")
rows = [json.loads(path.read_text()) for path in paths]
expected = {(rank, seed) for rank in (1, 2, 4, 8) for seed in (101, 202)}
actual = {(row["rank"], row["seed"]) for row in rows}
if actual != expected or any(row["status"] != "pass" for row in rows):
    raise SystemExit(f"Invalid/incomplete sweep: {actual}")

summary = {
    "status": "pass",
    "worker_count": len(rows),
    "results": sorted(rows, key=lambda row: (row["rank"], row["seed"])),
    "by_rank": {}
}
for rank in (1, 2, 4, 8):
    group = [row for row in rows if row["rank"] == rank]
    summary["by_rank"][str(rank)] = {
        "median_seconds": statistics.median(row["train_seconds"] for row in group),
        "median_fp32_mse": statistics.median(row["test_mse_fp32"] for row in group),
        "median_lattice16_mse": statistics.median(row["test_mse_lattice16"] for row in group),
        "adapter_parameters": group[0]["adapter_parameters"]
    }

Path("lora_sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
