#!/usr/bin/env python3
"""Compare deterministic storage outputs from x86-64 and ARM64 runners."""
from __future__ import annotations
import json
import sys
from pathlib import Path

KEYS = (
    "block", "domain_block", "domain_step", "iterations", "range_records",
    "model_bytes", "model_sha256", "model_compressed_bytes", "model_codec",
    "stored_model_bytes", "residual_raw_bytes", "residual_compressed_bytes",
    "exact_bundle_bytes", "exact_roundtrip", "reconstructed_sha256", "exact_sha256",
    "mse", "mae", "psnr_db", "residual_entropy_bits_per_symbol",
    "exact_bundle_vs_raw_zlib", "exact_bundle_vs_png", "raw_to_exact_bundle_ratio",
)

def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_cross_arch.py X86_REPORT ARM_REPORT")
    first, second = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:]]
    assert first["source"] == second["source"], "source data differs by architecture"
    assert len(first["sweep"]) == len(second["sweep"]) == 12
    for left, right in zip(first["sweep"], second["sweep"]):
        for key in KEYS:
            if left[key] != right[key]:
                raise AssertionError("cross-architecture mismatch %s/%s at %s: %r != %r" %
                    (left["block"], left["iterations"], key, left[key], right[key]))
    assert first["selected"] == second["selected"], "selected exact bundle differs"
    assert first["volume"]["sha256"] == second["volume"]["sha256"], "volume bytes differ"
    assert first["volume"]["record_kinds_reverse"] == [2, 1, 3]
    assert second["volume"]["record_kinds_reverse"] == [2, 1, 3]
    assert first["volume"]["readback_exact"] and second["volume"]["readback_exact"]
    assert first["volume"]["torn_tail_bytes_removed"] == second["volume"]["torn_tail_bytes_removed"]
    print("PASS: 12 IFS configurations, selected exact bundle and volume match across x86-64/ARM64")

if __name__ == "__main__":
    main()
