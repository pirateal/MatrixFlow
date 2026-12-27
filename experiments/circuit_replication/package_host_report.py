#!/usr/bin/env python3
"""Validate and package per-host MatrixFlow circuit benchmark evidence."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import subprocess
from datetime import datetime, timezone

MIB = 1024 * 1024
TARGET_L3_BYTES = 480 * MIB


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def cpu_model() -> str:
    try:
        result = subprocess.run(
            ["lscpu"], capture_output=True, text=True, check=False
        )
        for line in result.stdout.splitlines():
            if line.lower().startswith("model name:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def validate_benchmark(path: str, label: str, expected_schema: str) -> dict:
    report = read_json(path)
    if report.get("schema") != expected_schema:
        raise ValueError(
            f"{label}: schema {report.get('schema')!r}, expected {expected_schema!r}"
        )
    results = report.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError(f"{label}: missing non-empty results")
    failures = [row for row in results if row.get("exact") is not True]
    if failures:
        raise ValueError(f"{label}: {len(failures)} benchmark points are not exact")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--alu", required=True)
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--feedback", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    candidate = read_json(args.candidate)
    model = str(candidate.get("cpu_model", ""))
    l3_bytes = int(candidate.get("observed_unique_visible_l3_bytes", 0))
    if "6975P-C" not in model.upper():
        raise ValueError(f"wrong CPU model: {model!r}")
    if l3_bytes != TARGET_L3_BYTES:
        raise ValueError(f"wrong visible L3 size: {l3_bytes} bytes")

    alu = validate_benchmark(
        args.alu, "isolated ALU", "matrixflow.icrb.v1"
    )
    pipeline = validate_benchmark(
        args.pipeline, "stateful pipeline", "matrixflow.pipeline.v1"
    )
    feedback = validate_benchmark(
        args.feedback, "recurrent feedback", "matrixflow.feedback.v1"
    )

    try:
        compiler = subprocess.run(
            ["g++", "--version"], capture_output=True, text=True, check=False
        ).stdout.splitlines()[0]
    except (OSError, IndexError):
        compiler = "unknown"

    try:
        meminfo = pathlib.Path("/proc/meminfo").read_text(encoding="utf-8")
        mem_total = next(
            (line.split(":", 1)[1].strip() for line in meminfo.splitlines()
             if line.startswith("MemTotal:")),
            "unknown",
        )
    except OSError:
        mem_total = "unknown"

    result = {
        "schema": "matrixflow.6975pc.circuit-host-bench.v1",
        "measured_utc": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z"),
        "machine": {
            "cpu_model": model,
            "logical_cpus": candidate.get("logical_cpus"),
            "platform": candidate.get("platform", platform.platform()),
            "runner_name": candidate.get("runner_name", os.getenv("RUNNER_NAME")),
            "runner_os": candidate.get("runner_os", os.getenv("RUNNER_OS")),
            "runner_arch": candidate.get("runner_arch", os.getenv("RUNNER_ARCH")),
            "visible_l3_bytes": l3_bytes,
            "visible_l3_mib": l3_bytes / MIB,
            "l3_groups": candidate.get("l3_groups", []),
            "memory_total_kib": mem_total,
            "compiler": compiler,
        },
        "source_hardware_probe": candidate,
        "benchmark_reports": {
            "isolated_alu": alu,
            "stateful_pipeline": pipeline,
            "recurrent_feedback": feedback,
        },
        "interpretation": (
            "Measured on an exact-model GitHub-hosted VM. L3 is guest-visible; "
            "requested working-set size does not prove cache residency, and "
            "this is not evidence of dedicated physical cache ownership."
        ),
    }
    pathlib.Path(args.output).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print("CIRCUIT_HOST_REPORT_VALIDATED=true")
    print(f"CPU={model}")
    print(f"VISIBLE_L3_MIB={l3_bytes / MIB:.0f}")
    print(f"ALU_POINTS={len(alu['results'])}")
    print(f"PIPELINE_POINTS={len(pipeline['results'])}")
    print(f"FEEDBACK_POINTS={len(feedback['results'])}")
    print(f"REPORT={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
