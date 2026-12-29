#!/usr/bin/env python3
from seed_lattice_expansion import (
    BLOCK_BYTES, SEED_BYTES, expand, make_seed, make_source,
    make_residual, apply_residual, evaluate,
)

def main():
    for seed_kind in ("structured", "random-seed"):
        seed = make_seed(seed_kind)
        base = expand(seed, BLOCK_BYTES)
        assert len(base) == BLOCK_BYTES
        for kind in ("formula", "sparse-1pct", "sparse-10pct", "random"):
            source = make_source(kind, base)
            residual = make_residual(base, source)
            assert apply_residual(base, residual) == source
            result = evaluate(seed_kind + "/" + kind, source, seed)
            assert result["exact"]
            assert result["source_sha256"] == result["reconstructed_sha256"]
    print("PASS: 256 KiB seed expansion and sparse residual recovery are exact")

if __name__ == "__main__":
    main()
