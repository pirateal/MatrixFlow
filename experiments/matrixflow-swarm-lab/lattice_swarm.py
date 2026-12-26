#!/usr/bin/env python3
"""Distributed search for high-activity FP4-style 16-state lattice rules."""
import argparse, json, math, random
from collections import Counter
from pathlib import Path

N = 16
STEPS = 18
CANDIDATES = 96

def evaluate(candidate):
    rng = random.Random(20261227 + candidate * 7919)
    a, b, c, d = [rng.randrange(16) for _ in range(4)]
    grid = [[rng.randrange(16) for _ in range(N)] for _ in range(N)]
    seen = set()
    activity = 0
    for t in range(STEPS):
        flat = tuple(v for row in grid for v in row)
        seen.add(flat)
        nxt = [[0] * N for _ in range(N)]
        for y in range(N):
            for x in range(N):
                center = grid[y][x]
                north = grid[(y-1) % N][x]
                east = grid[y][(x+1) % N]
                south = grid[(y+1) % N][x]
                west = grid[y][(x-1) % N]
                # Directional nonlinear coupling in Z16.
                value = (a*center + b*(north*east) +
                         c*(south ^ west) + d*(north+south+east+west) +
                         (t * (center ^ east))) & 15
                nxt[y][x] = value
                activity += value != center
        grid = nxt
    counts = Counter(v for row in grid for v in row)
    total = N*N
    entropy = -sum((n/total)*math.log2(n/total) for n in counts.values())
    score = round((len(seen) * 0.35) + (entropy * 10.0) +
                  (activity / (N*N*STEPS) * 20.0), 8)
    return {"candidate": candidate, "coefficients": [a,b,c,d],
            "score": score, "unique_states": len(seen),
            "final_entropy_bits": round(entropy, 6),
            "activity_ratio": round(activity/(N*N*STEPS), 6)}

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--worker-index", type=int, required=True)
    w.add_argument("--workers", type=int, required=True)
    w.add_argument("--output", required=True)
    ag = sub.add_parser("aggregate")
    ag.add_argument("--results-glob", required=True)
    ag.add_argument("--workers", type=int, required=True)
    ag.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "worker":
        results = [evaluate(i) for i in range(CANDIDATES)
                   if i % args.workers == args.worker_index]
        payload = {"worker": args.worker_index, "workers": args.workers,
                   "candidate_count": len(results), "results": results}
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
        print(f"worker {args.worker_index}: evaluated {len(results)} candidates")
    else:
        files = sorted(Path(".").glob(args.results_glob))
        shards = [json.loads(f.read_text()) for f in files]
        ids = [r["candidate"] for s in shards for r in s["results"]]
        if len(shards) != args.workers or sorted(ids) != list(range(CANDIDATES)):
            raise SystemExit(f"coverage failure: shards={len(shards)}, candidates={len(ids)}")
        best = max((r for s in shards for r in s["results"]), key=lambda r: r["score"])
        report = {"experiment": "MatrixFlow 16-state nonlinear lattice swarm",
                  "workers": len(shards), "candidates_verified": len(ids),
                  "best_candidate": best,
                  "top_10": sorted((r for s in shards for r in s["results"]),
                                   key=lambda r: r["score"], reverse=True)[:10],
                  "coverage": "PASS"}
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        print(f"PASS: {len(ids)} candidates; best={best['candidate']} score={best['score']}")
if __name__ == "__main__":
    main()
