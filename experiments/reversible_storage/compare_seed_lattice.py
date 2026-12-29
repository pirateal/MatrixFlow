#!/usr/bin/env python3
"""Compare deterministic seed-lattice expansion reports across architectures."""
from __future__ import annotations
import json, sys
from pathlib import Path

def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_seed_lattice.py X86_REPORT ARM_REPORT")
    a, b = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:]]
    for key in ("block_bytes", "seed_bytes", "formula"):
        assert a[key] == b[key], key
    assert len(a["rows"]) == len(b["rows"])
    keys = ("dataset", "raw_bytes", "seed_bytes", "residual_bytes",
            "block_header_bytes", "per_block_description_bytes",
            "including_shared_program_bytes", "expansion_ratio_vs_per_block_description",
            "expansion_ratio_including_shared_program", "changed_byte_count",
            "source_sha256", "reconstructed_sha256", "exact")
    for left, right in zip(a["rows"], b["rows"]):
        for key in keys:
            if left[key] != right[key]:
                raise AssertionError("%s mismatch for %s" % (key, left["dataset"]))
    print("PASS: seed-lattice exact reconstruction and size accounting match x86-64/ARM64")

if __name__ == "__main__":
    main()
