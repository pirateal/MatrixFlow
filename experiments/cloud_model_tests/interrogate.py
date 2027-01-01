import json
import os
import pathlib
import sys
import time
from openai import OpenAI

TARGETS = {
    "glm": {
        "model": "zai-glm-5-4",
        "base_url": "https://api.mistral.ai/v1",
        "output": "model-test-output/cloud-models/glm-5-4.json",
    },
    "astra": {
        "model": "gpt-6.3-astra",
        "base_url": None,
        "output": "model-test-output/cloud-models/gpt-6-3-astra.json",
    },
}

PROBES = [
    {
        "name": "reasoning",
        "prompt": (
            "A system has three services A, B, and C. A must finish before B; "
            "C must finish before B; A and C can run in parallel. Durations are "
            "A=7 seconds, C=11 seconds, B=5 seconds. What is the minimum total "
            "completion time? Explain briefly and state the critical path."
        ),
    },
    {
        "name": "code_debugging",
        "prompt": (
            "Review this Python function: def unique(items): seen=set(); return "
            "[x for x in items if not (x in seen or seen.add(x))]. Does it preserve "
            "input order and remove duplicates? Explain the truthiness detail, "
            "identify limitations, and give a clearer implementation."
        ),
    },
]

def main(kind: str) -> int:
    cfg = TARGETS[kind]
    key = os.environ.get("API_KEY", "").strip()
    if not key:
        print("SKIPPED: API_KEY not configured")
        return 0

    client = OpenAI(api_key=key, base_url=cfg["base_url"])
    report = {
        "provider": "Mistral Cloud" if kind == "glm" else "OpenAI API",
        "model_requested": cfg["model"],
        "device": "hosted cloud inference",
        "probes": [],
    }

    for probe in PROBES:
        started = time.perf_counter()
        item = {"name": probe["name"], "status": "error"}
        try:
            response = client.chat.completions.create(
                model=cfg["model"],
                messages=[
                    {"role": "system", "content": "Answer accurately and concisely. Show key reasoning, not hidden chain-of-thought."},
                    {"role": "user", "content": probe["prompt"]},
                ],
                temperature=0,
                max_tokens=700,
            )
            choice = response.choices[0]
            item.update({
                "status": "success",
                "answer": choice.message.content,
                "finish_reason": choice.finish_reason,
                "usage": response.usage.model_dump() if response.usage else None,
                "model_returned": response.model,
            })
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {str(exc)[:1200]}"
        item["latency_seconds"] = round(time.perf_counter() - started, 3)
        report["probes"].append(item)
        print(json.dumps(item, ensure_ascii=False))

    report["success_count"] = sum(p["status"] == "success" for p in report["probes"])
    report["total_probes"] = len(PROBES)
    report["qualification"] = (
        "PASS" if report["success_count"] == len(PROBES)
        else "PARTIAL" if report["success_count"] else "FAIL"
    )
    out = pathlib.Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"QUALIFICATION={report['qualification']}")
    return 0 if report["success_count"] else 1

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in TARGETS:
        raise SystemExit("usage: interrogate.py [glm|astra]")
    raise SystemExit(main(sys.argv[1]))
