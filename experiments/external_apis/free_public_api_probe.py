#!/usr/bin/env python3
"""Probe public APIs that claim useful no-registration access. No keys, no cookies."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

UA = "MatrixFlow-Free-API-Probe/1.0 (+https://github.com/pirateal/MatrixFlow)"
TIMEOUT = 18

CASES = [
    {
        "name": "Open-Meteo forecast",
        "kind": "GET",
        "url": "https://api.open-meteo.com/v1/forecast?latitude=-33.8688&longitude=151.2093&current=temperature_2m,wind_speed_10m",
        "expect": "json",
        "check": lambda d, t: isinstance(d, dict) and "current" in d and "current_units" in d,
        "use": "Weather/context for simulations and agent tools; free non-commercial tier, attribution required.",
    },
    {
        "name": "OSV vulnerability database",
        "kind": "POST",
        "url": "https://api.osv.dev/v1/query",
        "body": {"package": {"name": "openssl", "ecosystem": "Debian"}, "version": "1.1.1n"},
        "expect": "json",
        "check": lambda d, t: isinstance(d, dict) and "vulns" in d,
        "use": "Dependency and software vulnerability checks for coding agents.",
    },
    {
        "name": "Wikipedia REST",
        "kind": "GET",
        "url": "https://en.wikipedia.org/api/rest_v1/page/summary/Matrix_(mathematics)",
        "expect": "json",
        "check": lambda d, t: isinstance(d, dict) and bool(d.get("title")) and bool(d.get("extract")),
        "use": "General reference retrieval and short summaries.",
    },
    {
        "name": "Wikidata SPARQL/entity API",
        "kind": "GET",
        "url": "https://www.wikidata.org/w/api.php?action=wbgetentities&ids=Q Australia&format=json".replace(" ", "%20"),
        "expect": "json",
        "check": lambda d, t: isinstance(d, dict) and "entities" in d,
        "use": "Structured entity facts and knowledge-graph lookups.",
    },
    {
        "name": "GitHub public REST API",
        "kind": "GET",
        "url": "https://api.github.com/rate_limit",
        "expect": "json",
        "check": lambda d, t: isinstance(d, dict) and "resources" in d and "rate" in d["resources"],
        "use": "Public repository metadata and development-agent integrations; unauthenticated rate limits apply.",
    },
    {
        "name": "arXiv Atom search",
        "kind": "GET",
        "url": "https://export.arxiv.org/api/query?search_query=all:matrix%20computation&max_results=1",
        "expect": "xml",
        "check": lambda d, t: "<feed" in t and "<entry" in t,
        "use": "Research-paper discovery and metadata.",
    },
    {
        "name": "Jina Reader (no key)",
        "kind": "GET",
        "url": "https://r.jina.ai/http://example.com",
        "expect": "text",
        "check": lambda d, t: len(t.strip()) > 40,
        "use": "Turn web pages into model-friendly text; anonymous rate limits are lower.",
    },
    {
        "name": "Pollinations text generation (no key)",
        "kind": "GET",
        "url": "https://text.pollinations.ai/" + urllib.parse.quote("Reply with exactly: MATRIXFLOW_PUBLIC_API_OK"),
        "expect": "text",
        "check": lambda d, t: len(t.strip()) > 5,
        "use": "Potential unauthenticated LLM text generation; public service availability and fair-use limits can vary.",
    },
    {
        "name": "Hugging Face public model catalogue",
        "kind": "GET",
        "url": "https://huggingface.co/api/models?search=Qwen&limit=1",
        "expect": "json",
        "check": lambda d, t: isinstance(d, list),
        "use": "Discover public models and metadata; catalogue access is not proof of free inference.",
    },
    {
        "name": "OpenAlex scholarly works",
        "kind": "GET",
        "url": "https://api.openalex.org/works?search=matrix%20computation&per-page=1",
        "expect": "json",
        "check": lambda d, t: isinstance(d, dict) and "results" in d and "meta" in d,
        "use": "Scholarly search, citations, authors and institutions.",
    },
]

def request_case(case):
    headers = {"User-Agent": UA, "Accept": "application/json, text/plain, application/atom+xml, */*"}
    data = None
    if case["kind"] == "POST":
        headers["Content-Type"] = "application/json"
        data = json.dumps(case["body"]).encode()
    req = urllib.request.Request(case["url"], data=data, headers=headers, method=case["kind"])
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read(1_000_000)
            text = raw.decode("utf-8", errors="replace")
            status = resp.status
            content_type = resp.headers.get("Content-Type", "")
        parsed = None
        if case["expect"] == "json":
            parsed = json.loads(text)
        passed = 200 <= status < 300 and case["check"](parsed, text)
        detail = "response shape validated" if passed else "HTTP response received but expected payload shape was not found"
        return {
            "name": case["name"], "status": status, "passed": passed,
            "elapsed_ms": round((time.monotonic() - started) * 1000),
            "content_type": content_type, "detail": detail, "use": case["use"],
            "preview": text[:180].replace("\n", " "),
        }
    except urllib.error.HTTPError as e:
        body = e.read(300).decode("utf-8", errors="replace")
        return {"name": case["name"], "status": e.code, "passed": False,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "detail": "HTTP error: " + body[:180], "use": case["use"]}
    except Exception as e:
        return {"name": case["name"], "status": "ERROR", "passed": False,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "detail": type(e).__name__ + ": " + str(e)[:220], "use": case["use"]}

results = [request_case(c) for c in CASES]
report = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "registration_or_api_key_used": False,
    "credentials_used": False,
    "tests": results,
    "passed": sum(1 for r in results if r["passed"]),
    "total": len(results),
}
with open("free-api-probe.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
lines = [
    "# MatrixFlow public API probe",
    "",
    f"- Tested UTC: {report['generated_utc']}",
    "- API keys / registration / cookies: **none**",
    f"- Passed: **{report['passed']}/{report['total']}**",
    "",
    "| Service | Result | Latency | What it could provide |",
    "|---|---:|---:|---|",
]
for r in results:
    result = f"PASS ({r['status']})" if r["passed"] else f"FAIL ({r['status']})"
    lines.append(f"| {r['name']} | {result} | {r.get('elapsed_ms', 0)} ms | {r['use']} |")
    lines.append("")
    lines.append(f"  - {r['detail']}")
with open("free-api-probe.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for r in results:
    print(f"{'PASS' if r['passed'] else 'FAIL'} | {r['name']} | {r['status']} | {r.get('elapsed_ms')} ms | {r['detail']}")
print(f"SUMMARY: {report['passed']}/{report['total']} passed; no credentials used")
