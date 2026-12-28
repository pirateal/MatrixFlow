#!/usr/bin/env python3
"""Validate runtime CPU-feature output before any ISA-specific dispatch."""
import json
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: validate_cpu_features.py cpu-features.json")
with open(sys.argv[1], "r", encoding="utf-8") as f:
    report = json.load(f)
assert report.get("schema") == "matrixflow-cpu-features-v1", "unexpected schema"
arch = report.get("architecture")
assert arch in {"x86_64", "x86", "aarch64", "arm", "riscv", "unknown"}, f"unknown architecture: {arch}"
hardware = report.get("hardware_features", {})
usable = report.get("usable_features", {})
os_state = report.get("os_state", {})
assert set(hardware) == set(usable), "hardware/usable feature sets differ"
if usable.get("avx2", False):
    assert hardware.get("avx2", False) and os_state.get("avx_state_enabled", False), "AVX2 usable without OS AVX state"
if usable.get("avx512f", False):
    assert hardware.get("avx512f", False) and os_state.get("avx512_state_enabled", False), "AVX-512 usable without OS state"
if arch.startswith("x86"):
    assert not usable.get("neon", False) and not usable.get("sve", False), "ARM feature reported usable on x86"
if arch == "aarch64":
    assert not usable.get("avx", False) and not usable.get("avx2", False), "x86 feature reported usable on ARM"
print(f"CPU feature report valid: {arch}")
