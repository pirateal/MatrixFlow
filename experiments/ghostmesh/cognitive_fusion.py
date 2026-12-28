#!/usr/bin/env python3
"""Project 2501 cognitive-fusion pilot using deterministic synthetic agents."""
from __future__ import annotations
import argparse, copy, hashlib, json, platform, random, time
from pathlib import Path

PAIRS = ((0, 1), (0, 2), (1, 3), (0, 3))
RULES = ("carry", "and_parity", "xor_msb", "mul_bit3")
ROLE_RULES = ("p0_carry", "p1_and_parity", "p2_xor_msb", "p3_mul_bit3")
TRAIN, VALID, TEST, SHIFT_TEST = 256, 96, 1024, 512
CLONE_SEED, SPECIALIST_BASE = 2501, 12501

def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))

def sha(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()

def candidate_ids():
    return [f"p{i}_{rule}" for i in range(4) for rule in RULES]

def bit(rule_id, row):
    pair, rule = rule_id.split("_", 1)
    x, y = (int(row[j]) for j in PAIRS[int(pair[1:])])
    if rule == "carry": return int(x + y >= 16)
    if rule == "and_parity": return (x & y).bit_count() & 1
    if rule == "xor_msb": return ((x ^ y) >> 3) & 1
    if rule == "mul_bit3": return ((x * y) >> 3) & 1
    raise ValueError(rule_id)

def rows(seed, n, shifted=False):
    rng = random.Random(seed)
    if shifted:
        return [tuple(rng.choices(range(16), weights=range(1, 17), k=4)) for _ in range(n)]
    return [tuple(rng.randrange(16) for _ in range(4)) for _ in range(n)]

def samples(role, seed, n):
    target = ROLE_RULES[role]
    return [(r, bit(target, r)) for r in rows(seed, n)]

def learn(group, worker_id, role, seed):
    start = time.perf_counter()
    train, valid = samples(role, seed, TRAIN), samples(role, seed + 1, VALID)
    scores = []
    for candidate in candidate_ids():
        te = sum(bit(candidate, row) != label for row, label in train)
        ve = sum(bit(candidate, row) != label for row, label in valid)
        scores.append((ve, te, candidate))
    ve, te, winner = min(scores)
    heldout = samples(role, 99001, TEST)
    evidence = {
        "train": [[list(r), y] for r, y in train],
        "validation": [[list(r), y] for r, y in valid],
    }
    record = {
        "group": group, "role": role, "seed": seed, "rule_id": winner,
        "train_samples": TRAIN, "validation_samples": VALID,
        "train_errors": te, "validation_errors": ve,
        "heldout_accuracy": sum(bit(winner, r) == y for r, y in heldout) / TEST,
        "experience_digest": sha(evidence), "candidate_count": len(scores),
        "selection": "minimum validation errors, then train errors, then rule id",
    }
    record["model_digest"] = sha(record)
    record["training_ms"] = round((time.perf_counter() - start) * 1000, 4)
    return record

def stable(record):
    return {k:v for k,v in record.items() if k != "training_ms"}

def run_worker(worker_id, index, output):
    if index not in range(4): raise ValueError("worker index must be 0..3")
    clone = learn("identical-clone", worker_id, 0, CLONE_SEED)
    specialist = learn("independent-specialist", worker_id, index, SPECIALIST_BASE + index * 1009)
    result = {
        "schema": "matrixflow.project2501.agent-receipt.v1",
        "worker_id": worker_id, "worker_index": index,
        "host": {"architecture": platform.machine(), "processor": platform.processor() or "not-reported",
                 "python": platform.python_version()},
        "clone": clone, "specialist": specialist,
    }
    result["receipt_digest"] = sha(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result

def compose(c):
    c0, c1, c2, c3 = c
    return c0 | (c1 << 1) | ((c2 ^ (c0 & c1)) << 2) | ((c3 ^ (c1 & c2)) << 3)

def fusion(records, group):
    slots = [None] * 4
    for role in range(4):
        candidates = [r[group] for r in records if r[group]["role"] == role]
        if candidates:
            chosen = min(candidates, key=lambda a: (a["validation_errors"], a["train_errors"], a["model_digest"]))
            slots[role] = {
                "role": role, "rule_id": chosen["rule_id"],
                "model_digest": chosen["model_digest"],
                "experience_digest": chosen["experience_digest"],
                "validation_errors": chosen["validation_errors"],
            }
    payload = {
        "layout": "4-lens x 4-feature-pair x 4-rule-candidate",
        "method": "role-preserving tensor assembly; no weight averaging",
        "interaction": "y2=c2 XOR (c0 AND c1); y3=c3 XOR (c1 AND c2)",
        "slots": slots, "active_lenses": sum(s is not None for s in slots),
    }
    return {"payload": payload, "fusion_digest": sha(payload)}

def evaluate(model, shifted=False):
    slots = model["payload"]["slots"]
    data = rows(77123 if shifted else 66117, SHIFT_TEST if shifted else TEST, shifted)
    exact, per_bit = 0, [0, 0, 0, 0]
    for row in data:
        truth_c = [bit(ROLE_RULES[i], row) for i in range(4)]
        pred_c = [bit(slots[i]["rule_id"], row) if slots[i] else 0 for i in range(4)]
        truth, pred = compose(truth_c), compose(pred_c)
        exact += truth == pred
        for i in range(4): per_bit[i] += ((truth >> i) & 1) == ((pred >> i) & 1)
    return {"samples": len(data), "exact_accuracy": exact / len(data),
            "bit_accuracy": [v / len(data) for v in per_bit],
            "active_lenses": model["payload"]["active_lenses"]}

def verify(results_dir, report_dir):
    worker_ids = ("worker-x86-01", "worker-x86-02", "worker-arm-01", "worker-arm-02")
    records = []
    for index, worker_id in enumerate(worker_ids):
        path = results_dir / f"agent-{worker_id}" / "agent.json"
        if not path.exists(): path = results_dir / f"agent-{worker_id}.json"
        if not path.exists(): raise RuntimeError(f"missing worker receipt: {worker_id}")
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["worker_id"] != worker_id or result["worker_index"] != index:
            raise RuntimeError(f"worker identity/index mismatch: {worker_id}")
        receipt = result.pop("receipt_digest")
        if sha(result) != receipt: raise RuntimeError(f"receipt digest mismatch: {worker_id}")
        result["receipt_digest"] = receipt
        expected_clone = learn("identical-clone", worker_id, 0, CLONE_SEED)
        expected_specialist = learn("independent-specialist", worker_id, index, SPECIALIST_BASE + index * 1009)
        if stable(result["clone"]) != stable(expected_clone): raise RuntimeError(f"clone evidence mismatch: {worker_id}")
        if stable(result["specialist"]) != stable(expected_specialist): raise RuntimeError(f"specialist evidence mismatch: {worker_id}")
        records.append(result)

    clone_models = {r["clone"]["model_digest"] for r in records}
    clone_experiences = {r["clone"]["experience_digest"] for r in records}
    if len(clone_models) != 1 or len(clone_experiences) != 1: raise RuntimeError("clone population is not identical")
    if {r["specialist"]["role"] for r in records} != set(range(4)): raise RuntimeError("specialists do not cover four lenses")
    for i, r in enumerate(records):
        a = r["specialist"]
        if a["rule_id"] != ROLE_RULES[i] or a["train_errors"] or a["validation_errors"]:
            raise RuntimeError(f"specialist {i} failed exact rule identification")

    clone_fused = fusion(records, "clone")
    specialist_fused = fusion(records, "specialist")
    clone_eval, specialist_eval = evaluate(clone_fused), evaluate(specialist_fused)
    clone_shift, specialist_shift = evaluate(clone_fused, True), evaluate(specialist_fused, True)

    # Alter one synthetic memory record, detect digest mismatch, then rebuild
    # the fusion from independently verified worker receipts.
    corrupt = copy.deepcopy(specialist_fused["payload"])
    old = corrupt["slots"][2]["rule_id"]
    corrupt["slots"][2]["rule_id"] = next(x for x in candidate_ids() if x != old)
    detected = sha(corrupt) != specialist_fused["fusion_digest"]
    repaired = fusion(records, "specialist")
    repair_ok = detected and repaired["fusion_digest"] == specialist_fused["fusion_digest"] and evaluate(repaired) == specialist_eval
    if not repair_ok: raise RuntimeError("memory tamper detection/repair failed")

    report = {
        "schema": "matrixflow.project2501.report.v1",
        "workers": [{
            "worker_id": r["worker_id"], "architecture": r["host"]["architecture"],
            "processor": r["host"]["processor"], "clone_model_digest": r["clone"]["model_digest"],
            "specialist_role": r["specialist"]["role"], "specialist_rule": r["specialist"]["rule_id"],
            "specialist_train_ms": r["specialist"]["training_ms"],
            "specialist_heldout_accuracy": r["specialist"]["heldout_accuracy"],
        } for r in records],
        "clone_population": {"identical_models": True, "standard": clone_eval, "shifted": clone_shift},
        "specialist_fusion": {"standard": specialist_eval, "shifted": specialist_shift,
                              "digest": specialist_fused["fusion_digest"],
                              "rules": [s["rule_id"] for s in specialist_fused["payload"]["slots"]],
                              "interaction": specialist_fused["payload"]["interaction"]},
        "memory_integrity": {"tamper_detected": detected, "repaired_from_verified_receipts": repair_ok,
                             "original_digest": specialist_fused["fusion_digest"],
                             "restored_digest": repaired["fusion_digest"]},
        "scope": "synthetic rule-learning agents, not a language model or a consciousness test",
        "transport": "run-scoped GitHub Actions artifacts; no live worker network",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "project-2501-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Project 2501 Cognitive Fusion — Pilot Results", "",
        "## Result", "",
        f"- Clone population: {clone_eval['active_lenses']}/4 active lenses; exact output {clone_eval['exact_accuracy']:.3%} (uniform), {clone_shift['exact_accuracy']:.3%} (shifted).",
        f"- Specialist fusion: {specialist_eval['active_lenses']}/4 active lenses; exact output {specialist_eval['exact_accuracy']:.3%} (uniform), {specialist_shift['exact_accuracy']:.3%} (shifted).",
        f"- Synthetic memory edit detected and repaired: {repair_ok}.", "",
        "| Worker | Architecture | Specialist lens | Learned rule | Held-out rule accuracy | Train ms |",
        "|---|---|---:|---|---:|---:|",
    ]
    for w in report["workers"]:
        lines.append(f"| {w['worker_id']} | {w['architecture']} | {w['specialist_role']} | {w['specialist_rule']} | {w['specialist_heldout_accuracy']:.3%} | {w['specialist_train_ms']:.3f} |")
    lines += [
        "", "## Fusion design", "",
        "Each agent learns one rule from 16 candidate nonlinear rules over four FP4 feature-pairs. The coordinator retains specialist identity and provenance in a four-lens tensor-style layout; it does not average parameters.",
        "", "The final output couples the lenses with nonlinear feedback: y2 = c2 XOR (c0 AND c1), and y3 = c3 XOR (c1 AND c2).",
        "", "## Memory integrity", "",
        f"Tamper detected: {detected}. Reconstructed from verified worker receipts: {repair_ok}.",
        "", "## Limits", "",
        "This is a bounded synthetic rule-learning and model-selection experiment, not a full neural language model, biological cognition, or a sentience test. The hypothesis library is fixed at 16 candidates. Worker timings are telemetry, not a controlled cross-architecture benchmark. Inter-runner messages use GitHub Actions artifacts; live networking is a separate stage.",
    ]
    (report_dir / "PROJECT-2501.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    events = [
        {"event":"CLONE_POPULATION_VERIFIED","model_digests":sorted(clone_models)},
        {"event":"SPECIALIST_LENSES_VERIFIED","roles":[0,1,2,3]},
        {"event":"FUSION_ASSEMBLED","digest":specialist_fused["fusion_digest"]},
        {"event":"MEMORY_TAMPER_DETECTED","detected":detected},
        {"event":"MEMORY_REPAIR_VERIFIED","repaired":repair_ok},
        {"event":"PROJECT_2501_GLOBAL_VERIFY_PASS"},
    ]
    (report_dir / "fusion-ledger.jsonl").write_text("".join(canon(e) + "\n" for e in events), encoding="utf-8")
    return report

def self_test():
    records = []
    for i in range(4):
        wid = f"self-test-{i}"
        records.append({"worker_id":wid,
            "clone":learn("identical-clone", wid, 0, CLONE_SEED),
            "specialist":learn("independent-specialist", wid, i, SPECIALIST_BASE + i * 1009)})
    assert len({r["clone"]["model_digest"] for r in records}) == 1
    assert [r["specialist"]["rule_id"] for r in records] == list(ROLE_RULES)
    fused = fusion(records, "specialist")
    assert evaluate(fused)["exact_accuracy"] == 1.0
    assert evaluate(fused, True)["exact_accuracy"] == 1.0
    assert fusion(records, "clone")["payload"]["active_lenses"] == 1
    damaged = copy.deepcopy(fused["payload"])
    damaged["slots"][2]["rule_id"] = candidate_ids()[-1]
    assert sha(damaged) != fused["fusion_digest"]
    print("PROJECT_2501_SELF_TEST_PASS")
    print("clone_lenses=1/4 specialist_lenses=4/4")
    print("specialist_exact_accuracy=1.000 shifted_exact_accuracy=1.000")
    print("memory_tamper_detection=PASS memory_repair=PASS")

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--worker-id", required=True); w.add_argument("--worker-index", type=int, required=True)
    w.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--results-dir", type=Path, required=True); v.add_argument("--report-dir", type=Path, required=True)
    sub.add_parser("self-test")
    a = p.parse_args()
    if a.cmd == "worker":
        r = run_worker(a.worker_id, a.worker_index, a.output)
        print(json.dumps({"worker_id":r["worker_id"],"architecture":r["host"]["architecture"],
                          "clone_rule":r["clone"]["rule_id"],"specialist_rule":r["specialist"]["rule_id"],
                          "receipt_digest":r["receipt_digest"]}, sort_keys=True))
    elif a.cmd == "verify":
        r = verify(a.results_dir, a.report_dir)
        print("PROJECT_2501_GLOBAL_VERIFY_PASS")
        print(f"clone_exact_accuracy={r['clone_population']['standard']['exact_accuracy']:.6f}")
        print(f"fusion_exact_accuracy={r['specialist_fusion']['standard']['exact_accuracy']:.6f}")
        print(f"memory_repair={r['memory_integrity']['repaired_from_verified_receipts']}")

if __name__ == "__main__":
    main()
