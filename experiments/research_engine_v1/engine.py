#!/usr/bin/env python3
"""Reproducible MatrixFlow Experimental Research Engine v1 (stdlib + NumPy)."""
from __future__ import annotations
import hashlib, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("MATRIXFLOW_RESULTS", "matrixflow-research-results"))
OUT.mkdir(parents=True, exist_ok=True)

def command(args: list[str]) -> str:
    try:
        return subprocess.run(args, text=True, capture_output=True, timeout=12).stdout.strip()
    except Exception as exc:
        return "unavailable: " + str(exc)

def hardware_probe() -> dict:
    cpuinfo = Path("/proc/cpuinfo")
    meminfo = Path("/proc/meminfo")
    cpu = {}
    flags = []
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.startswith(("model name", "vendor_id", "cache size")):
                k, v = line.split(":", 1); cpu.setdefault(k.strip(), v.strip())
            elif line.startswith("flags") and not flags:
                flags = line.split(":", 1)[1].split()
    memory = {}
    if meminfo.exists():
        for line in meminfo.read_text(errors="ignore").splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:")):
                k, v = line.split(":", 1); memory[k] = v.strip()
    disk = shutil.disk_usage(".")
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "cpu": cpu,
        "cpu_flags": flags, "memory": memory,
        "lscpu": command(["lscpu"]), "cache_topology": command(["lscpu", "-C"]),
        "disk_bytes": {"total": disk.total, "used": disk.used, "free": disk.free},
        "probe_note": "Guest-visible inventory; flags and cache sizes require functional/host-level verification."
    }

def make_lattice(shape: Iterable[int], seed: int = 20261227, modulus: int = 16):
    import numpy as np
    dims = tuple(int(x) for x in shape)
    if not dims or any(x < 1 for x in dims):
        raise ValueError("shape must contain positive dimensions")
    rng = np.random.default_rng(seed)
    return rng.integers(0, modulus, size=dims, dtype=np.uint8)

def nonlinear_lattice(x):
    """Deterministic nonlinear map over Z16; deliberately not claimed invertible."""
    import numpy as np
    x = np.asarray(x, dtype=np.uint8)
    return ((x * x + 3 * x + np.roll(x, 1, axis=-1)) & 15).astype(np.uint8)

def fp4_pack_roundtrip(symbols: int = 1_000_000) -> dict:
    import numpy as np
    if symbols <= 0 or symbols % 2:
        raise ValueError("symbols must be a positive even number")
    x = np.arange(symbols, dtype=np.uint8) & 15
    packed = (x[0::2] | (x[1::2] << 4)).astype(np.uint8)
    y = np.empty_like(x)
    y[0::2] = packed & 15
    y[1::2] = (packed >> 4) & 15
    digest = lambda a: hashlib.sha256(a.tobytes()).hexdigest()
    return {"symbols": symbols, "packed_bytes": int(packed.nbytes),
            "input_bytes": int(x.nbytes), "exact": bool(np.array_equal(x, y)),
            "input_sha256": digest(x), "reconstructed_sha256": digest(y)}

def z16_tiled_matmul(size: int = 192, tile: int = 32, seed: int = 19) -> dict:
    import numpy as np
    if size < 1 or tile < 1:
        raise ValueError("size and tile must be positive")
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 16, (size, size), dtype=np.uint8)
    b = rng.integers(0, 16, (size, size), dtype=np.uint8)
    reference = (a.astype(np.uint32) @ b.astype(np.uint32)) & 15
    start = time.perf_counter()
    acc = np.zeros((size, size), dtype=np.uint32)
    for k in range(0, size, tile):
        stop = min(k + tile, size)
        acc += a[:, k:stop].astype(np.uint32) @ b[k:stop, :].astype(np.uint32)
    elapsed = time.perf_counter() - start
    actual = acc & 15
    return {"shape": [size, size], "tile": tile, "ring": "Z/16Z",
            "elapsed_seconds": elapsed,
            "integer_ops_estimate": 2 * size ** 3,
            "exact_vs_reference": bool(np.array_equal(reference, actual))}

def run_suite() -> dict:
    import numpy as np
    started = time.time()
    x = make_lattice((8, 8, 8))
    nonlinear = nonlinear_lattice(x)
    fp4 = fp4_pack_roundtrip()
    z16 = z16_tiled_matmul()
    report = {
        "schema": "matrixflow.research-engine.v1",
        "run_id": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(started)),
        "timestamp_unix": started, "python": sys.version,
        "numpy": np.__version__, "hardware": hardware_probe(),
        "experiments": {
            "lattice_8x8x8": {"shape": list(x.shape), "symbols": int(x.size),
                              "sha256": hashlib.sha256(x.tobytes()).hexdigest()},
            "nonlinear_map": {"shape": list(nonlinear.shape),
                              "unique_input_values": int(np.unique(x).size),
                              "unique_output_values": int(np.unique(nonlinear).size),
                              "is_invertible": False},
            "fp4_nibble_pack": fp4, "z16_tiled_matmul": z16
        }
    }
    report["status"] = "PASS" if fp4["exact"] and z16["exact_vs_reference"] else "FAIL"
    return report

def main() -> int:
    report = run_suite()
    stamp = report["run_id"]
    (OUT / (stamp + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    with (OUT / "experiments.jsonl").open("a") as f:
        f.write(json.dumps(report, separators=(",", ":")) + "\n")
    summary = ["# MatrixFlow Research Engine v1", "",
               "- Status: " + report["status"],
               "- Logical CPUs: " + str(report["hardware"]["logical_cpus"]),
               "- NumPy: " + report["numpy"], "",
               "## Checks", ""]
    for name, item in report["experiments"].items():
        summary.append("- " + name + ": " + json.dumps(item, sort_keys=True))
    (OUT / "summary.md").write_text("\n".join(summary) + "\n")
    print(json.dumps({"status": report["status"], "output": str(OUT),
                      "experiments": list(report["experiments"])}, indent=2))
    return 0 if report["status"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
