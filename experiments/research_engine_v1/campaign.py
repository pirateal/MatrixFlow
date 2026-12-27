#!/usr/bin/env python3
"""Long-running deterministic MatrixFlow research campaign.

Runs broad correctness/property sweeps and repeated CPU measurements. This is
an exploratory benchmark, not a claim of hardware acceleration.
"""
from __future__ import annotations
import csv, hashlib, json, os, platform, statistics, time
from pathlib import Path
import numpy as np
from engine import make_lattice, nonlinear_lattice, fp4_pack_roundtrip

OUT = Path("matrixflow-research-results")
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = int(os.environ.get("MF_CAMPAIGN_SEEDS", "100"))
REPEATS = int(os.environ.get("MF_BENCH_REPEATS", "5"))

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def run_lattice_campaign():
    shapes = [(16,16), (8,8,8), (4,4,4,4), (2,2,2,2,2,2), (3,5,7,2)]
    rows = []
    for shape_index, shape in enumerate(shapes):
        for seed in range(SEEDS):
            x = make_lattice(shape, seed=20261227 + seed + shape_index*100000)
            y = nonlinear_lattice(x)
            rows.append({
                "shape": "x".join(map(str, shape)), "seed": seed,
                "elements": int(x.size), "input_sha256": digest(x),
                "output_sha256": digest(y),
                "input_unique": int(np.unique(x).size),
                "output_unique": int(np.unique(y).size),
                "input_entropy": entropy(x), "output_entropy": entropy(y),
                "range_ok": bool(int(y.max()) < 16 and int(y.min()) >= 0),
            })
    return rows

def entropy(x):
    counts = np.bincount(np.asarray(x, dtype=np.uint8).ravel(), minlength=16)
    p = counts[counts > 0] / counts.sum()
    return float(-(p*np.log2(p)).sum())

def run_fp4_campaign():
    sizes = [2, 16, 256, 4096, 65536, 1_000_000]
    return [dict(symbols=n, **fp4_pack_roundtrip(n)) for n in sizes]

def run_matmul_campaign():
    rows = []
    for size in (64, 96, 128, 192, 256):
        rng = np.random.default_rng(70000 + size)
        a = rng.integers(0,16,(size,size),dtype=np.uint8)
        b = rng.integers(0,16,(size,size),dtype=np.uint8)
        aa, bb = a.astype(np.uint32), b.astype(np.uint32)
        t0 = time.perf_counter()
        reference = (aa @ bb) & 15
        reference_time = time.perf_counter() - t0
        for tile in (8,16,32,64):
            timings, exact = [], True
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                acc = np.zeros((size,size), dtype=np.uint32)
                for k in range(0,size,tile):
                    end = min(k+tile,size)
                    acc += aa[:,k:end] @ bb[k:end,:]
                timings.append(time.perf_counter()-t0)
                exact = exact and bool(np.array_equal(reference, acc & 15))
            rows.append({
                "size": size, "tile": tile, "repeats": REPEATS,
                "reference_seconds": reference_time,
                "median_seconds": statistics.median(timings),
                "min_seconds": min(timings),
                "max_seconds": max(timings),
                "exact_vs_reference": exact,
                "estimated_integer_ops": 2*size**3,
            })
    return rows

def main():
    started = time.time()
    lattice = run_lattice_campaign()
    fp4 = run_fp4_campaign()
    matmul = run_matmul_campaign()
    report = {
        "schema": "matrixflow.research-campaign.v1",
        "started_unix": started, "duration_seconds": time.time()-started,
        "host": {"platform": platform.platform(), "logical_cpus": os.cpu_count(),
                 "numpy": np.__version__},
        "parameters": {"seeds_per_shape": SEEDS, "benchmark_repeats": REPEATS},
        "counts": {"lattice_cases": len(lattice), "fp4_roundtrips": len(fp4),
                   "matmul_configurations": len(matmul)},
        "lattice": lattice, "fp4_roundtrips": fp4, "matmul": matmul,
        "status": "PASS" if all(r["range_ok"] for r in lattice)
                  and all(r["exact"] for r in fp4)
                  and all(r["exact_vs_reference"] for r in matmul) else "FAIL",
        "caveats": [
            "A passing property test establishes only the tested properties.",
            "Entropy is a distribution statistic, not a measure of recoverable information.",
            "The nonlinear map is not assumed invertible.",
            "NumPy timing is host- and library-dependent; no speedup is inferred from correctness.",
            "The conventional and tiled paths use identical uint32 arithmetic modulo 16."
        ]
    }
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(started))
    (OUT/f"campaign-{stamp}.json").write_text(json.dumps(report,indent=2)+"\n")
    (OUT/"campaign-latest.json").write_text(json.dumps(report,indent=2)+"\n")
    with (OUT/"campaign-history.jsonl").open("a") as f:
        f.write(json.dumps({k:v for k,v in report.items() if k not in ("lattice","fp4_roundtrips","matmul")},separators=(",",":"))+"\n")
    with (OUT/"campaign-matmul.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(matmul[0]))
        writer.writeheader(); writer.writerows(matmul)
    summary = [
        "# MatrixFlow automated research campaign", "",
        f"- Status: **{report['status']}**",
        f"- Lattice property cases: {len(lattice)} across 5 unequal/multidimensional shapes",
        f"- FP4 exact round trips: {len(fp4)}",
        f"- Matrix benchmark configurations: {len(matmul)}",
        f"- Repeats per matrix configuration: {REPEATS}",
        f"- Duration: {report['duration_seconds']:.2f}s", "",
        "## Interpretation", *[f"- {s}" for s in report["caveats"]]
    ]
    (OUT/"campaign-summary.md").write_text("\n".join(summary)+"\n")
    print(json.dumps({"status":report["status"],"counts":report["counts"],
                      "duration_seconds":report["duration_seconds"]},indent=2))
    return 0 if report["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
