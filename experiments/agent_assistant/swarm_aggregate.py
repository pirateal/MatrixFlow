#!/usr/bin/env python3
"""Combine independent agent artifacts into an auditable swarm report."""
import glob, json, statistics

rows=[]
for path in sorted(glob.glob("results/worker-*/swarm-result.json")+glob.glob("results/swarm-result.json")):
    try:
        with open(path,encoding="utf-8") as f: rows.append(json.load(f))
    except Exception as exc: print("WARN",path,str(exc))
with open("SWARM_REPORT.md","w",encoding="utf-8") as out:
    out.write("# MatrixFlow eight-agent CPU swarm report\n\n")
    out.write("Workers completed: **%d/8**\n\n" % len(rows))
    if rows:
        times=[r["elapsed_ms"] for r in rows]
        rates=[r["tokens_per_second"] for r in rows if isinstance(r.get("tokens_per_second"),(int,float))]
        ttft=[r["time_to_first_token_ms"] for r in rows if isinstance(r.get("time_to_first_token_ms"),(int,float))]
        out.write("- Slowest worker latency: %.2fs\n- Median worker latency: %.2fs\n" %
                  (max(times)/1000,statistics.median(times)/1000))
        if ttft: out.write("- Median time to first token: %.0fms\n" % statistics.median(ttft))
        if rates: out.write("- Median per-worker generation rate: %.2f tokens/s\n" % statistics.median(rates))
    out.write("\n> Workers answer independently and do not exchange messages during generation. This measures parallel throughput and model suitability, not collaborative convergence or an eightfold single-response speedup.\n")
    for r in rows:
        out.write("\n## Agent %s — %s\n\n" % (r["agent_id"],r["role"]))
        out.write("- Model: `%s`\n- Latency: %.2fs\n- First token: %s ms\n- Tokens: %s\n- Generation rate: %s tokens/s\n\n" %
                  (r["model"],r["elapsed_ms"]/1000,r.get("time_to_first_token_ms"),
                   r.get("eval_count"),r.get("tokens_per_second")))
        out.write(r["answer"].strip()+"\n")
    if len(rows)<8: out.write("\n## Incomplete workers\n\n%d worker(s) did not produce an artifact.\n" % (8-len(rows)))
print("SWARM_AGGREGATE %d/8" % len(rows))
if not rows: raise SystemExit("No swarm worker results")
