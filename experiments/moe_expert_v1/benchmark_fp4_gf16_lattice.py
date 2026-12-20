"""Small reproducible CPU benchmark for exact GF(16) symbol contractions."""
from __future__ import annotations
import argparse
import json
import time
import torch
from fp4_gf16_lattice import gf16_matvec, gf16_matvec_streaming, pack_nibbles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=int, default=64)
    p.add_argument("--in-features", type=int, default=128)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--output", default="fp4_gf16_benchmark.json")
    a = p.parse_args()
    if min(a.batch, a.out, a.in_features, a.repeats) < 1:
        p.error("all dimensions and repeats must be positive")
    torch.manual_seed(a.seed)
    w = torch.randint(0, 16, (a.out, a.in_features), dtype=torch.uint8)
    x = torch.randint(0, 16, (a.batch, a.in_features), dtype=torch.uint8)
    # Warm-up, exactness check and separate schedule timings.
    y = gf16_matvec(w, x)
    streaming = gf16_matvec_streaming(w, x)
    if not torch.equal(streaming, y):
        raise RuntimeError("streaming schedule disagrees with full-product reference")
    samples = []
    streaming_samples = []
    for _ in range(a.repeats):
        start = time.perf_counter()
        candidate = gf16_matvec(w, x)
        samples.append((time.perf_counter() - start) * 1000)
        if not torch.equal(candidate, y):
            raise RuntimeError("non-deterministic GF(16) output")
        start = time.perf_counter()
        candidate_streaming = gf16_matvec_streaming(w, x)
        streaming_samples.append((time.perf_counter() - start) * 1000)
        if not torch.equal(candidate_streaming, y):
            raise RuntimeError("streaming schedule changed output")
    packed_weight_bytes = pack_nibbles(w).numel()
    packed_activation_bytes = pack_nibbles(x).numel()
    report = {
        "experiment": "MatrixFlow GF(16) symbol-domain lattice contraction",
        "seed": a.seed,
        "device": "cpu",
        "shape": {"batch": a.batch, "out_features": a.out, "in_features": a.in_features},
        "arithmetic": "GF(2)[x]/(x^4+x+1), multiply then XOR-reduce",
        "packed_weight_bytes": packed_weight_bytes,
        "packed_activation_bytes": packed_activation_bytes,
        "unpacked_weight_bytes_uint8": w.numel(),
        "unpacked_activation_bytes_uint8": x.numel(),
        "full_product_tensor": {
            "median_ms": sorted(samples)[len(samples)//2],
            "samples_ms": samples,
            "temporary_product_elements": a.batch * a.out * a.in_features
        },
        "streaming_feature_fold": {
            "median_ms": sorted(streaming_samples)[len(streaming_samples)//2],
            "samples_ms": streaming_samples,
            "temporary_product_elements_upper_bound": a.batch * a.out
        },
        "output_checksum": int(y.to(torch.int64).sum()),
        "caveat": "Reference implementation; not compared to optimized GEMM and makes no speed claim."
    }
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
