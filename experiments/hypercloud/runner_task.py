#!/usr/bin/env python3
"""Fixed, CPU-only task executor for the HyperCloud GitHub Actions runner."""
from __future__ import annotations
import base64, hashlib, json, os, platform, sys, time


def fp4_truth_table():
    # Exhaust all 16 two-input Boolean functions over the four input pairs.
    pairs = ((0, 0), (0, 1), (1, 0), (1, 1))
    checked = 0
    for descriptor in range(16):
        observed = tuple((descriptor >> i) & 1 for i in range(4))
        for i, pair in enumerate(pairs):
            x, y = pair
            bit = (descriptor >> ((x << 1) | y)) & 1
            assert bit == observed[i]
        checked += 1
    return {"descriptors_checked": checked, "input_rows_per_descriptor": 4,
            "total_truth_values_checked": checked * 4, "exact": True}


def cpu_benchmark(payload):
    name = payload["benchmark"]
    iterations = payload.get("iterations", 1)
    size = payload.get("size", 32)
    start = time.perf_counter()
    if name == "fp4_truth_table":
        result = None
        for _ in range(iterations):
            result = fp4_truth_table()
        operations = iterations * result["total_truth_values_checked"]
    elif name == "matrix_multiply":
        # Small deterministic integer matrix workload; no GPU libraries.
        a = [[(i * 3 + j * 5) % 16 for j in range(size)] for i in range(size)]
        b = [[(i * 7 + j * 2) % 16 for j in range(size)] for i in range(size)]
        checksum = 0
        for _ in range(iterations):
            for i in range(size):
                for j in range(size):
                    value = 0
                    for k in range(size):
                        value += a[i][k] * b[k][j]
                    checksum = (checksum + value) & 0xFFFFFFFF
        operations = iterations * size * size * size * 2
        result = {"checksum": checksum, "size": size, "iterations": iterations}
    else:
        raise ValueError("benchmark_not_allowed")
    elapsed = time.perf_counter() - start
    result.update({"elapsed_seconds": elapsed, "operation_count": operations,
                   "operations_per_second": operations / max(elapsed, 1e-12),
                   "execution_device": "CPU"})
    return result




def _unpack_fp4_base64(encoded, count):
    if not isinstance(encoded, str) or len(encoded) > 8192:
        raise ValueError("invalid_fp4_payload")
    try:
        packed = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise ValueError("invalid_fp4_base64") from exc
    if count < 0 or len(packed) != (count + 1) // 2:
        raise ValueError("packed_fp4_length_mismatch")
    if count & 1 and packed and (packed[-1] & 0xF0):
        raise ValueError("nonzero_fp4_padding_nibble")
    cells = bytearray(count)
    for i in range(count):
        cells[i] = ((packed[i >> 1] >> 4) & 15) if i & 1 else (packed[i >> 1] & 15)
    return cells


def _pack_fp4_base64(cells):
    packed = bytearray((len(cells) + 1) // 2)
    for i, value in enumerate(cells):
        if type(value) is not int or not 0 <= value <= 15:
            raise ValueError("cell_state_outside_fp4_range")
        if i & 1:
            packed[i >> 1] |= value << 4
        else:
            packed[i >> 1] = value
    return base64.b64encode(packed).decode("ascii"), packed


def ca3d_partition_step(payload):
    """Execute one 3D CA partition update from a packed one-cell halo."""
    if not isinstance(payload, dict) or set(payload) != {"core_shape", "halo_fp4_base64"}:
        raise ValueError("invalid_ca3d_payload_fields")
    shape = payload["core_shape"]
    if (not isinstance(shape, list) or len(shape) != 3
            or any(type(v) is not int or not 1 <= v <= 32 for v in shape)):
        raise ValueError("invalid_ca3d_core_shape")
    lx, ly, lz = shape
    core_count = lx * ly * lz
    if core_count > 4096:
        raise ValueError("ca3d_partition_too_large")
    hx, hy, hz = lx + 2, ly + 2, lz + 2
    halo = _unpack_fp4_base64(payload["halo_fp4_base64"], hx * hy * hz)
    out = bytearray(core_count)

    def index(x, y, z, sx, sy):
        return (z * sy + y) * sx + x

    for z in range(1, lz + 1):
        for y in range(1, ly + 1):
            for x in range(1, lx + 1):
                i = index(x, y, z, hx, hy)
                active = (
                    (halo[i - 1] == 1) + (halo[i + 1] == 1)
                    + (halo[i - hx] == 1) + (halo[i + hx] == 1)
                    + (halo[i - hx * hy] == 1) + (halo[i + hx * hy] == 1)
                )
                current = halo[i]
                out[index(x - 1, y - 1, z - 1, lx, ly)] = (
                    1 if active in (2, 3) else 0
                ) if current == 0 else ((current + 1) & 15)

    encoded, packed = _pack_fp4_base64(out)
    return {
        "core_fp4_base64": encoded,
        "core_cells": core_count,
        "core_sha256": hashlib.sha256(packed).hexdigest(),
        "execution_device": "CPU",
    }


def execute(task_type, payload):
    if not isinstance(payload, dict):
        raise ValueError("payload_must_be_object")
    if task_type in {"matrixflow.health_check", "matrixflow.fp4_truth_table"}:
        if payload:
            raise ValueError("payload_not_allowed_for_task_type")
    elif task_type == "matrixflow.ca3d.partition_step":
        return ca3d_partition_step(payload)
    elif task_type == "matrixflow.cpu_benchmark":
        if set(payload) - {"benchmark", "iterations", "size"}:
            raise ValueError("unsupported_benchmark_fields")
        if payload.get("benchmark") not in {"fp4_truth_table", "matrix_multiply"}:
            raise ValueError("benchmark_not_allowed")
        iterations, size = payload.get("iterations", 1), payload.get("size", 32)
        if type(iterations) is not int or not 1 <= iterations <= 10000:
            raise ValueError("iterations_out_of_range")
        if type(size) is not int or not 1 <= size <= 32:
            raise ValueError("size_out_of_range")
        if payload["benchmark"] == "matrix_multiply" and iterations > 3:
            raise ValueError("matrix_multiply_iteration_limit")
    else:
        raise ValueError("task_type_not_allowed")
    if task_type == "matrixflow.health_check":
        return {"ok": True, "platform": platform.platform(), "machine": platform.machine(),
                "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                "python": platform.python_version(), "execution_device": "CPU"}
    if task_type == "matrixflow.fp4_truth_table":
        return fp4_truth_table()
    return cpu_benchmark(payload)


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: runner_task.py TASK_TYPE ARCHITECTURE PAYLOAD_JSON")
    task_type, architecture, payload_text = sys.argv[1:]
    expected = "aarch64" if architecture == "aarch64" else "x86_64"
    actual = platform.machine().lower()
    if actual not in ({expected, "arm64"} if expected == "aarch64" else {expected, "amd64"}):
        raise SystemExit("runner_architecture_mismatch: expected %s, got %s" % (expected, actual))
    payload = json.loads(payload_text)
    result = execute(task_type, payload)
    print(json.dumps({"architecture": architecture, "result": result}, sort_keys=True))


if __name__ == "__main__":
    main()
