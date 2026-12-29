#!/usr/bin/env python3
"""Cross-architecture comparison for reversible FP4-state lattice image coding."""
from __future__ import annotations
import json, sys
from pathlib import Path

KEYS = (
    "variant", "axes", "codec", "packed_bytes", "packed_sha256",
    "compressed_bytes", "container_bytes", "container_vs_same_codec_raw",
    "container_vs_png", "raw_to_container_ratio", "exact_roundtrip",
    "reconstructed_sha256",
)

def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_fp4_lattice_cross_arch.py X86_REPORT ARM_REPORT")
    first, second = [json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]]
    assert first["transform_definition"] == second["transform_definition"]
    assert set(first["datasets"]) == set(second["datasets"])
    for name in first["datasets"]:
        left, right = first["datasets"][name], second["datasets"][name]
        assert left["source"] == right["source"], name + " source mismatch"
        assert len(left["sweep"]) == len(right["sweep"]) == 15
        for a, b in zip(left["sweep"], right["sweep"]):
            for key in KEYS:
                if a[key] != b[key]:
                    raise AssertionError("%s mismatch %s: %r != %r" % (name, key, a[key], b[key]))
        for key in KEYS:
            if left["best"][key] != right["best"][key]:
                raise AssertionError("%s best mismatch at %s" % (name, key))
    print("PASS: FP4 state-lattice encodings and exact reconstructions match across x86-64/ARM64")

if __name__ == "__main__":
    main()
