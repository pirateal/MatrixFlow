#!/usr/bin/env python3
"""Download every selectable MatrixFlow model to disk without keeping multiple models in RAM."""
import json, subprocess, sys
from pathlib import Path

registry = json.loads(Path(__file__).with_name("model_registry.json").read_text())
models = [m["id"] for m in registry["models"] if m.get("selectable")]
for index, model in enumerate(models, 1):
    print(f"[{index}/{len(models)}] Pulling {model}", flush=True)
    result = subprocess.run(["ollama", "pull", model], text=True)
    if result.returncode:
        print(f"ERROR: pull failed for {model}", file=sys.stderr, flush=True)
        raise SystemExit(result.returncode)
print(f"Provisioned {len(models)} selectable models. Weights remain on disk; Ollama loads one model at a time.", flush=True)
