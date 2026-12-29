#!/usr/bin/env python3
"""Compare exact reversible-wavelet results across native CPU architectures."""
from __future__ import annotations
import json, sys
from pathlib import Path

KEYS = (
    "levels", "codec", "codec_id", "coefficient_count", "coefficient_min",
    "coefficient_max", "coefficient_sha256", "encoded_payload_bytes",
    "compressed_payload_bytes", "container_bytes", "exact_roundtrip",
    "reconstructed_sha256", "container_vs_raw_zlib", "container_vs_png",
    "raw_to_container_ratio",
)

def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_wavelet_cross_arch.py X86_REPORT ARM_REPORT")
    first, second = [json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]]
    assert set(first["datasets"]) == set(second["datasets"])
    for name in first["datasets"]:
        left, right = first["datasets"][name], second["datasets"][name]
        assert left["source"] == right["source"], name + " source mismatch"
        assert len(left["sweep"]) == len(right["sweep"]) == 12
        for a, b in zip(left["sweep"], right["sweep"]):
            for key in KEYS:
                if a[key] != b[key]:
                    raise AssertionError("%s cross-architecture mismatch at %s: %r != %r" %
                                         (name, key, a[key], b[key]))
        for key in KEYS:
            if left["best"][key] != right["best"][key]:
                raise AssertionError("%s best deterministic field mismatch at %s" % (name, key))
    print("PASS: reversible 5/3 coefficient streams, exact reconstructions and deterministic best codecs match x86-64/ARM64; timing is architecture-specific")

if __name__ == "__main__":
    main()
