#!/usr/bin/env python3
"""Runner A: propose bounded per-working-set native tile sizes from hardware metadata."""
import argparse
import json
import os
import urllib.request
from datetime import datetime, timezone

ALLOWED_TILES = (16, 32, 64)
WORKLOADS = (
    "tiny_l1_candidate",
    "medium_l2_candidate",
    "previous_reference",
    "large_llc_candidate",
)


def ask_model(hardware):
    cpu = hardware.get("cpu", {})
    payload = {
        "cpu_model": cpu.get("model", "unknown"),
        "architecture": cpu.get("architecture", "unknown"),
        "logical_cpus": cpu.get("logical_cpus", 0),
        "cache": cpu.get("cache", []),
    }
    prompt = (
        "You are choosing cache tile sizes for a fixed, already-compiled CPU matrix kernel. "
        "Choose one tile from [16,32,64] for each workload name: "
        + ", ".join(WORKLOADS)
        + ". Hardware profile: " + json.dumps(payload)
        + ". Workloads: tiny 32x32x32; medium 128x128x128; reference 384x256x320; "
          "large 768x768x768. Return JSON only with keys "
          + json.dumps({name: 64 for name in WORKLOADS})
        + " and a short reason field. Do not generate code or invent tile values."
    )
    body = json.dumps({
        "model": "qwen2.5:0.5b",
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "num_predict": 160}
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=body,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        result = json.load(response)
    return json.loads(result["response"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.hardware, encoding="utf-8") as handle:
        hardware = json.load(handle)

    source = "ollama:qwen2.5:0.5b"
    reason = "AI selected bounded tile policy"
    try:
        if os.environ.get("OLLAMA_AVAILABLE", "false").lower() != "true":
            raise RuntimeError("Ollama model setup did not complete")
        answer = ask_model(hardware)
        tiles = {name: int(answer[name]) for name in WORKLOADS}
        if any(value not in ALLOWED_TILES for value in tiles.values()):
            raise ValueError("AI proposed a tile outside the allowlist")
        reason = str(answer.get("reason", reason))[:240]
    except Exception as exc:
        source = "bounded-fallback"
        tiles = {name: 64 for name in WORKLOADS}
        reason = "Deterministic fallback: " + str(exc)[:180]

    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "proposal_source": source,
        "hardware_source": {
            "cpu_model": hardware.get("cpu", {}).get("model", "unknown"),
            "architecture": hardware.get("cpu", {}).get("architecture", "unknown"),
        },
        "allowed_tiles": list(ALLOWED_TILES),
        "candidate_tiles": tiles,
        "reason": reason,
        "execution_policy": "Only allowlisted integer tile parameters are consumed by the verifier; no generated source is executed."
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
