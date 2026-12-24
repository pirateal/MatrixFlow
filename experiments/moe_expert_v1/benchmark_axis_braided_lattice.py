import argparse
import json
import statistics
import time
import numpy as np
from axis_braided_lattice import AxisBraidedWeights, AxisBraidedCell, make_structured_weight


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="16,16,8,8")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--output", default="")
    a = p.parse_args()
    shape = tuple(map(int, a.shape.split(",")))
    if len(shape) != 4 or any(n < a.rank for n in shape):
        p.error("shape must have four dimensions, each >= rank")
    w = make_structured_weight(shape, rank=a.rank, seed=19)
    model = AxisBraidedWeights.fit(w, (a.rank,) * 4)
    rng = np.random.default_rng(23)
    x = rng.normal(size=(a.batch, shape[1], shape[3])).astype(np.float32)
    dense = lambda: np.einsum("oipq,biq->bop", w, x, optimize=True)
    dense_y = dense()
    approx_y = model.project(x)
    random_w = rng.normal(size=shape).astype(np.float32)
    random_model = AxisBraidedWeights.fit(random_w, (a.rank,) * 4)
    random_error = float(np.linalg.norm(random_model.reconstruct() - random_w) / np.linalg.norm(random_w))
    timings = {"dense_ms": [], "lattice_ms": []}
    for i in range(a.warmup + a.repeats):
        t = time.perf_counter()
        dense()
        td = (time.perf_counter() - t) * 1e3
        t = time.perf_counter()
        model.project(x)
        tl = (time.perf_counter() - t) * 1e3
        if i >= a.warmup:
            timings["dense_ms"].append(td)
            timings["lattice_ms"].append(tl)
    cell = AxisBraidedCell(model)
    out = None
    for _ in range(20):
        out = cell.step(x)
    rec = {
        "experiment": "Axis-Braided Tucker Feedback (ABTF) v0.1",
        "backend": "NumPy CPU",
        "shape": shape,
        "ranks": model.ranks,
        "batch": a.batch,
        "dense_weight_bytes": model.dense_bytes,
        "lattice_weight_bytes": model.storage_bytes,
        "storage_fraction": model.storage_bytes / model.dense_bytes,
        "weight_relative_l2_error": float(np.linalg.norm(model.reconstruct() - w) / np.linalg.norm(w)),
        "random_full_rank_control_relative_l2_error": random_error,
        "output_relative_l2_error": float(np.linalg.norm(approx_y - dense_y) / np.linalg.norm(dense_y)),
        "dense_median_ms": statistics.median(timings["dense_ms"]),
        "lattice_median_ms": statistics.median(timings["lattice_ms"]),
        "timings": timings,
        "feedback_max_abs_after_20_steps": float(np.max(np.abs(out))),
        "caveat": "Synthetic structured tensor; NumPy CPU reference; timings are host-specific and no speedup is claimed. Random full-rank control exposes when low-rank structure is absent."
    }
    rendered = json.dumps(rec, indent=2)
    print(rendered)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(rendered + "\n")


if __name__ == "__main__":
    main()
