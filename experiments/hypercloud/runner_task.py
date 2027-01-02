#!/usr/bin/env python3
"""Fixed, CPU-only task executor for the HyperCloud GitHub Actions runner."""
from __future__ import annotations
import json, os, platform, sys, time\nfrom pathlib import Path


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


def hardware_inventory():
    """Read bounded, read-only Linux CPU, memory, cache and ISA information."""
    cpuinfo = {}
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                cpuinfo.setdefault(key.strip().lower(), value.strip())
    except OSError:
        pass
    memory_total = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                memory_total = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    caches = {}
    cache_root = Path("/sys/devices/system/cpu/cpu0/cache")
    try:
        for index in cache_root.glob("index*"):
            try:
                level = (index / "level").read_text().strip()
                size_text = (index / "size").read_text().strip().upper()
                multiplier = 1024 * 1024 if size_text.endswith("M") else 1024 if size_text.endswith("K") else 1
                size_bytes = int(size_text.rstrip("KM")) * multiplier
                caches[level] = max(caches.get(level, 0), size_bytes)
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    flags = set(cpuinfo.get("flags", cpuinfo.get("features", "")).lower().split())
    relevant = sorted(flags.intersection({
        "sse4_2", "avx", "avx2", "avx512f", "avx512bw", "avx512_vnni",
        "neon", "asimd", "sve", "sve2"
    }))
    return {
        "cpu_model": cpuinfo.get("model name") or cpuinfo.get("model") or platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
        "memory_total_bytes": memory_total,
        "cache_bytes_by_level": caches,
        "cpu_features": relevant,
    }


def execute(task_type, payload):
    if not isinstance(payload, dict):
        raise ValueError("payload_must_be_object")
    if task_type in {"matrixflow.health_check", "matrixflow.fp4_truth_table"}:
        if payload:
            raise ValueError("payload_not_allowed_for_task_type")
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
