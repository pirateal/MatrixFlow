"""End-to-end client smoke test for a MatrixFlow remote CUDA tile."""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import time

from mf_cuda_worker import remote_matmul


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--token", default=os.environ.get("MF_CUDA_TOKEN"))
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    if not args.token:
        parser.error("set MF_CUDA_TOKEN or pass --token")
    n = args.size
    # Two square FP32 inputs must fit in one 16 MiB MF frame.
    if not 1 <= n <= 1448:
        parser.error("--size must be between 1 and 1448")

    # Deterministic, non-random inputs make the smoke test reproducible.
    a_values = [((i * 7 + 3) % 31 - 15) / 16.0 for i in range(n * n)]
    b_values = [((i * 11 + 5) % 29 - 14) / 16.0 for i in range(n * n)]
    a = struct.pack("<" + "f" * len(a_values), *a_values)
    b = struct.pack("<" + "f" * len(b_values), *b_values)

    started = time.perf_counter()
    output, metadata = remote_matmul(
        args.host, args.port, args.token, a, b, n, n, n, sequence=1
    )
    round_trip_ms = (time.perf_counter() - started) * 1000.0

    # Independent CPU reference check. This is intentionally small and slow;
    # it validates correctness rather than benchmarking the host CPU.
    c = struct.unpack("<" + "f" * (n * n), output)
    if n <= 512:
        for row in range(n):
            for col in range(n):
                expected = sum(
                    a_values[row * n + inner] * b_values[inner * n + col]
                    for inner in range(n)
                )
                actual = c[row * n + col]
                if abs(actual - expected) > max(1e-3, abs(expected) * 1e-4):
                    raise SystemExit(
                        f"CORRECTNESS_FAIL row={row} col={col} "
                        f"expected={expected} actual={actual}"
                    )
        verified = True
    else:
        verified = False

    print("MATRIXFLOW_REMOTE_CUDA_PASS")
    print("device:", metadata.get("device", "unknown"))
    print("shape:", metadata.get("shape"))
    print("gpu_elapsed_ms:", round(float(metadata.get("elapsed_ms", 0.0)), 3))
    print("network_round_trip_ms:", round(round_trip_ms, 3))
    print("output_sha256:", hashlib.sha256(output).hexdigest())
    print("cpu_reference_verified:", verified)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
