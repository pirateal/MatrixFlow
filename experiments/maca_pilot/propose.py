#!/usr/bin/env python3
"""Runner A: ask a small local model to choose a bounded matrix-kernel candidate."""
import argparse
import json
import os
import urllib.request
from datetime import datetime, timezone

ALLOWED_BLOCKS = (8, 16, 32, 64)

def ask_model():
    prompt = (
        "You are optimizing a CPU integer matrix multiplication experiment. "
        "Choose exactly one row block size from 8, 16, 32, 64. "
        "Return JSON only in this schema: {\"strategy\":\"row_blocked_int32\","
        "\"block_rows\":16,\"reason\":\"short reason\"}. "
        "Do not return code or any other strategy. The verifier checks correctness."
    )
    body = json.dumps({
        "model": "qwen2.5:0.5b",
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "num_predict": 120}
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=body,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        payload = json.load(response)
    return json.loads(payload["response"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = "ollama:qwen2.5:0.5b"
    try:
        if os.environ.get("OLLAMA_AVAILABLE", "false").lower() != "true":
            raise RuntimeError("Ollama model setup did not complete")
        proposal = ask_model()
        if proposal.get("strategy") != "row_blocked_int32":
            raise ValueError("Unsupported strategy")
        block = int(proposal.get("block_rows"))
        if block not in ALLOWED_BLOCKS:
            raise ValueError("Block size outside allowlist")
        reason = str(proposal.get("reason", "AI-selected candidate"))[:240]
    except Exception as exc:
        # Keep the experiment reproducible if model download/inference is unavailable.
        source = "bounded-fallback"
        block = 32
        reason = "Deterministic fallback because AI proposal was unavailable or invalid: " + str(exc)[:160]

    result = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "proposal_source": source,
        "candidate": {"strategy": "row_blocked_int32", "block_rows": block},
        "reason": reason,
        "allowed_block_rows": list(ALLOWED_BLOCKS)
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
