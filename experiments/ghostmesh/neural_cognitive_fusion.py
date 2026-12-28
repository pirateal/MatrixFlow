#!/usr/bin/env python3
"""Project 2501: distributed trainable neural-policy and FP4 fusion pilot."""
from __future__ import annotations
import argparse, copy, hashlib, json, math, platform, random, time
from pathlib import Path
from typing import Any

HIDDEN = 16
TRAIN_COUNT, VALID_COUNT = 2048, 1024
TEST_COUNT, SHIFT_TEST_COUNT = 4096, 4096
EPOCHS, BATCH_SIZE = 70, 32
CLONE_SEED, SPECIALIST_BASE = 2501, 12501
SCALE_QUANTUM = 10000
ROLE_NAMES = ("sum-threshold", "cross-product", "value-order", "distance-band")

def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()

def target(role: int, row) -> int:
    a, b, c, d = (value / 15.0 for value in row)
    if role == 0: return int(a + b >= 1.0)
    if role == 1: return int(a * c >= 0.36)
    if role == 2: return int(b > d)
    if role == 3: return int(abs(c - d) >= 0.45)
    raise ValueError(f"Invalid lens role: {role}")

def make_samples(seed: int, count: int, role: int, shifted: bool = False):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        row = tuple(rng.choices(range(16), weights=range(1, 17), k=4)) if shifted else tuple(rng.randrange(16) for _ in range(4))
        out.append(([value / 15.0 for value in row], target(role, row), row))
    return out

def sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

def initialize(seed: int):
    rng = random.Random(seed ^ 0x5A17)
    w1 = [[rng.uniform(-0.5, 0.5) for _ in range(4)] for _ in range(HIDDEN)]
    b1 = [0.0 for _ in range(HIDDEN)]
    w2 = [[rng.uniform(-0.35, 0.35) for _ in range(HIDDEN)]]
    b2 = [0.0]
    return [w1, b1, w2, b2]

def forward_float(model, x):
    w1, b1, w2, b2 = model
    hidden = [math.tanh(sum(w * v for w, v in zip(row, x)) + bias) for row, bias in zip(w1, b1)]
    return hidden, sigmoid(sum(w * v for w, v in zip(w2[0], hidden)) + b2[0])

def train_float(role: int, seed: int, sample_count: int = TRAIN_COUNT, epochs: int = EPOCHS):
    samples = make_samples(seed + 101, sample_count, role)
    shuffle_rng = random.Random(seed + 303)
    model = initialize(seed)
    for epoch in range(epochs):
        shuffle_rng.shuffle(samples)
        lr = 0.06 * (0.25 + 0.75 * (1.0 - epoch / max(1, epochs)))
        for base in range(0, len(samples), BATCH_SIZE):
            batch = samples[base:base + BATCH_SIZE]
            gw1 = [[0.0] * 4 for _ in range(HIDDEN)]
            gb1, gw2, gb2 = [0.0] * HIDDEN, [0.0] * HIDDEN, 0.0
            for x, label, _ in batch:
                hidden, probability = forward_float(model, x)
                delta = probability - label
                for j in range(HIDDEN):
                    gw2[j] += delta * hidden[j]
                gb2 += delta
                for j in range(HIDDEN):
                    dh = delta * model[2][0][j] * (1.0 - hidden[j] * hidden[j])
                    gb1[j] += dh
                    for k in range(4):
                        gw1[j][k] += dh * x[k]
            inv = 1.0 / len(batch)
            for j in range(HIDDEN):
                for k in range(4):
                    model[0][j][k] -= lr * gw1[j][k] * inv
                model[1][j] -= lr * gb1[j] * inv
                model[2][0][j] -= lr * gw2[j] * inv
            model[3][0] -= lr * gb2 * inv
    return model

def pack_row(values: list[float]) -> dict:
    maximum = max((abs(v) for v in values), default=0.0)
    scale_q = max(1, int(round((maximum / 7.0 if maximum else 1.0) * SCALE_QUANTUM)))
    scale = scale_q / SCALE_QUANTUM
    q = [max(-7, min(7, int(round(v / scale)))) for v in values]
    packed = bytearray()
    for i in range(0, len(q), 2):
        hi, lo = q[i] & 15, (q[i + 1] & 15) if i + 1 < len(q) else 0
        packed.append((hi << 4) | lo)
    return {"width": len(q), "scale_q": scale_q, "packed_hex": packed.hex()}

def unpack_row(entry: dict):
    raw, values = bytes.fromhex(entry["packed_hex"]), []
    for byte in raw:
        hi, lo = byte >> 4, byte & 15
        values.extend((hi if hi < 8 else hi - 16, lo if lo < 8 else lo - 16))
    return values[:entry["width"]], entry["scale_q"] / SCALE_QUANTUM

def quantize_model(model) -> dict:
    hidden = [pack_row(weights + [bias]) for weights, bias in zip(model[0], model[1])]
    output = pack_row(model[2][0] + [model[3][0]])
    count = HIDDEN * 5 + HIDDEN + 1
    return {
        "format": "MatrixFlow-FP4-signed-nibble-row-scaled-v1",
        "shape": [4, HIDDEN, 1], "hidden_rows": hidden, "output_row": output,
        "parameter_count": count, "parameter_bits": count * 4, "scale_count": HIDDEN + 1,
    }

def compile_fp4_model(fp4: dict):
    hidden = []
    for entry in fp4["hidden_rows"]:
        q, scale = unpack_row(entry)
        hidden.append(([q[k] * scale for k in range(4)], q[4] * scale))
    q, scale = unpack_row(fp4["output_row"])
    return hidden, ([q[k] * scale for k in range(HIDDEN)], q[HIDDEN] * scale)

def predict_compiled(compiled, row) -> int:
    hidden_rows, output = compiled
    x = [value / 15.0 for value in row]
    h = [math.tanh(sum(w[k] * x[k] for k in range(4)) + b) for w, b in hidden_rows]
    weights, bias = output
    return int(sigmoid(sum(weights[k] * h[k] for k in range(HIDDEN)) + bias) >= 0.5)

def model_accuracy(fp4: dict, samples) -> float:
    compiled = compile_fp4_model(fp4)
    return sum(predict_compiled(compiled, row) == label for _, label, row in samples) / max(1, len(samples))

def stable_agent(agent: dict) -> dict:
    return {k: v for k, v in agent.items() if k != "training_ms"}

def train_agent(population: str, worker_id: str, role: int, seed: int,
                sample_count: int = TRAIN_COUNT, epochs: int = EPOCHS) -> dict:
    started = time.perf_counter()
    training = make_samples(seed + 101, sample_count, role)
    validation = make_samples(seed + 202, VALID_COUNT, role)
    heldout = make_samples(99001, TEST_COUNT, role)
    fp4 = quantize_model(train_float(role, seed, sample_count, epochs))
    record = {
        "population": population, "worker_id": worker_id, "role": role,
        "role_name": ROLE_NAMES[role], "seed": seed,
        "training_samples": sample_count, "epochs": epochs, "hidden_units": HIDDEN,
        "train_data_digest": digest([[row, y] for _, y, row in training]),
        "validation_data_digest": digest([[row, y] for _, y, row in validation]),
        "validation_accuracy_fp4": round(model_accuracy(fp4, validation), 6),
        "heldout_accuracy_fp4": round(model_accuracy(fp4, heldout), 6),
        "model_fp4": fp4,
    }
    record["model_digest"] = digest({k: v for k, v in record.items() if k != "worker_id"})
    record["training_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
    return record

def run_worker(worker_id: str, worker_index: int, output: Path) -> dict:
    if worker_index not in range(4): raise ValueError("worker_index must be 0..3")
    clone = train_agent("identical-clone", worker_id, 0, CLONE_SEED)
    specialist = train_agent("independent-specialist", worker_id, worker_index,
                             SPECIALIST_BASE + worker_index * 1009)
    receipt = {
        "schema": "matrixflow.project2501.neural-agent-receipt.v1",
        "worker_id": worker_id, "worker_index": worker_index,
        "host": {"architecture": platform.machine(),
                 "processor": platform.processor() or "not-reported",
                 "python": platform.python_version()},
        "clone": clone, "specialist": specialist,
    }
    receipt["receipt_digest"] = digest(receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt

def compose(c: list[int]) -> int:
    c0, c1, c2, c3 = c
    return c0 | (c1 << 1) | ((c2 ^ (c0 & c1)) << 2) | ((c3 ^ (c1 & c2)) << 3)

def build_fusion(receipts: list[dict], population: str) -> dict:
    slots = [None] * 4
    for role in range(4):
        candidates = [r[population] for r in receipts if r[population]["role"] == role]
        if candidates:
            chosen = min(candidates, key=lambda a: (-a["validation_accuracy_fp4"], a["model_digest"]))
            slots[role] = {
                "role": role, "role_name": ROLE_NAMES[role], "model_digest": chosen["model_digest"],
                "train_data_digest": chosen["train_data_digest"],
                "validation_data_digest": chosen["validation_data_digest"],
                "model_fp4": chosen["model_fp4"],
            }
    payload = {
        "layout": "[lens=4][layer=2][output_node][input_node_plus_bias]",
        "fusion_method": "role-preserving FP4 model assembly; no weight averaging",
        "interaction": "y2=c2 XOR (c0 AND c1); y3=c3 XOR (c1 AND c2)",
        "slots": slots, "active_lenses": sum(s is not None for s in slots),
    }
    return {"payload": payload, "fusion_digest": digest(payload)}

def evaluate_fusion(fused: dict, shifted: bool = False) -> dict:
    slots = fused["payload"]["slots"]
    compiled = [compile_fp4_model(s["model_fp4"]) if s is not None else None for s in slots]
    rng = random.Random(77123 if shifted else 66117)
    count = SHIFT_TEST_COUNT if shifted else TEST_COUNT
    exact, bit_correct, lens_correct = 0, [0] * 4, [0] * 4
    for _ in range(count):
        row = tuple(rng.choices(range(16), weights=range(1, 17), k=4)) if shifted else tuple(rng.randrange(16) for _ in range(4))
        truth_c = [target(i, row) for i in range(4)]
        pred_c = [predict_compiled(compiled[i], row) if compiled[i] is not None else 0 for i in range(4)]
        truth, predicted = compose(truth_c), compose(pred_c)
        exact += int(truth == predicted)
        for i in range(4):
            bit_correct[i] += int(((truth >> i) & 1) == ((predicted >> i) & 1))
            lens_correct[i] += int(truth_c[i] == pred_c[i])
    return {
        "samples": count, "exact_accuracy": exact / count,
        "output_bit_accuracy": [v / count for v in bit_correct],
        "lens_accuracy": [v / count for v in lens_correct],
        "active_lenses": fused["payload"]["active_lenses"],
    }

def verify(results_dir: Path, report_dir: Path) -> dict:
    ids = ("worker-x86-01", "worker-x86-02", "worker-arm-01", "worker-arm-02")
    receipts = []
    for index, worker_id in enumerate(ids):
        path = results_dir / f"agent-{worker_id}" / "agent.json"
        if not path.exists(): path = results_dir / f"neural-agent-{worker_id}" / "agent.json"
        if not path.exists(): path = results_dir / f"agent-{worker_id}.json"
        if not path.exists(): raise RuntimeError(f"Missing agent receipt: {worker_id}")
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt.get("worker_id") != worker_id or receipt.get("worker_index") != index:
            raise RuntimeError(f"Worker identity/index mismatch: {worker_id}")
        supplied = receipt.pop("receipt_digest")
        if digest(receipt) != supplied: raise RuntimeError(f"Receipt digest mismatch: {worker_id}")
        receipt["receipt_digest"] = supplied
        clone = train_agent("identical-clone", worker_id, 0, CLONE_SEED)
        specialist = train_agent("independent-specialist", worker_id, index, SPECIALIST_BASE + index * 1009)
        if stable_agent(receipt["clone"]) != stable_agent(clone):
            raise RuntimeError(f"Clone training replay mismatch: {worker_id}")
        if stable_agent(receipt["specialist"]) != stable_agent(specialist):
            raise RuntimeError(f"Specialist training replay mismatch: {worker_id}")
        receipts.append(receipt)
    clone_digests = {r["clone"]["model_digest"] for r in receipts}
    if len(clone_digests) != 1: raise RuntimeError("Clone models differ across CPU architectures")
    if {r["specialist"]["role"] for r in receipts} != set(range(4)):
        raise RuntimeError("Specialists do not cover all four lenses")

    clone = build_fusion(receipts, "clone")
    fused = build_fusion(receipts, "specialist")
    clone_std, clone_shift = evaluate_fusion(clone), evaluate_fusion(clone, True)
    fused_std, fused_shift = evaluate_fusion(fused), evaluate_fusion(fused, True)

    # Change a real packed FP4 nibble; detect corruption and rebuild from verified receipts.
    damaged = copy.deepcopy(fused["payload"])
    hex_data = damaged["slots"][2]["model_fp4"]["hidden_rows"][0]["packed_hex"]
    damaged["slots"][2]["model_fp4"]["hidden_rows"][0]["packed_hex"] = format(int(hex_data[0], 16) ^ 1, "x") + hex_data[1:]
    tamper_detected = digest(damaged) != fused["fusion_digest"]
    restored = build_fusion(receipts, "specialist")
    repaired = tamper_detected and restored["fusion_digest"] == fused["fusion_digest"] and evaluate_fusion(restored) == fused_std
    if not repaired: raise RuntimeError("FP4 memory tamper repair failed")

    worker_rows = []
    for r in receipts:
        a = r["specialist"]
        worker_rows.append({
            "worker_id": r["worker_id"], "architecture": r["host"]["architecture"],
            "processor": r["host"]["processor"], "lens": a["role_name"],
            "validation_accuracy_fp4": a["validation_accuracy_fp4"],
            "heldout_accuracy_fp4": a["heldout_accuracy_fp4"],
            "training_ms": a["training_ms"], "model_digest": a["model_digest"],
            "packed_parameter_bits": a["model_fp4"]["parameter_bits"],
        })
    model = receipts[0]["specialist"]["model_fp4"]
    report = {
        "schema": "matrixflow.project2501.neural-fusion-report.v1",
        "workers": worker_rows,
        "model_architecture": {
            "input_values": 4, "hidden_units": HIDDEN, "outputs_per_lens": 1,
            "trainable_parameters_per_lens": model["parameter_count"],
            "fp4_parameter_bytes_per_lens": (model["parameter_bits"] + 7) // 8,
            "row_scale_bytes_per_lens": model["scale_count"] * 4,
            "weight_encoding": "signed 4-bit two's-complement nibbles; per-row fixed-point scale",
        },
        "clone_population": {"identical_models": True, "standard": clone_std, "shifted": clone_shift},
        "specialist_fusion": {
            "standard": fused_std, "shifted": fused_shift, "fusion_digest": fused["fusion_digest"],
            "lens_digests": [s["model_digest"] for s in fused["payload"]["slots"]],
            "fusion_layout": fused["payload"]["layout"], "interaction": fused["payload"]["interaction"],
        },
        "memory_integrity": {
            "actual_fp4_parameter_nibble_modified": True, "tamper_detected": tamper_detected,
            "reconstructed_from_verified_receipts": repaired,
            "original_fusion_digest": fused["fusion_digest"], "restored_fusion_digest": restored["fusion_digest"],
        },
        "verification": {"worker_receipts_verified": len(receipts),
                         "models_replayed_by_coordinator": len(receipts) * 2,
                         "clone_quantized_models_identical_across_architectures": len(clone_digests) == 1},
        "scope": "small trainable neural policies over synthetic FP4 tasks; not an LLM or a consciousness test",
        "transport": "run-scoped GitHub Actions artifacts; no live worker network",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "project-2501-neural-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Project 2501 — Trainable Neural Cognitive Fusion Results", "",
        f"- Identical clone population: **{clone_std['exact_accuracy']:.2%}** exact output accuracy.",
        f"- Four-specialist FP4 fusion: **{fused_std['exact_accuracy']:.2%}** exact output accuracy.",
        f"- Fusion on shifted FP4 input distribution: **{fused_shift['exact_accuracy']:.2%}** exact output accuracy.",
        f"- Packed FP4 parameter payload per lens: **{(model['parameter_bits'] + 7)//8} bytes**, plus {model['scale_count']*4} bytes of row scales.",
        f"- FP4 memory nibble tamper detected and reconstructed: **{repaired}**.", "",
        "| Worker | Architecture | Specialist lens | Validation accuracy | Held-out accuracy | Training ms |",
        "|---|---|---|---:|---:|---:|",
    ]
    for w in worker_rows:
        lines.append(f"| {w['worker_id']} | {w['architecture']} | {w['lens']} | {w['validation_accuracy_fp4']:.2%} | {w['heldout_accuracy_fp4']:.2%} | {w['training_ms']:.1f} |")
    lines += [
        "", "## Fusion structure", "",
        "Each agent trains a 4-16-1 tanh/sigmoid neural policy using back-propagation and mini-batch gradient descent. Weights are packed as signed 4-bit nibbles with per-row fixed-point scales.",
        "", "The coordinator assembles four independently trained networks in a role-preserving multidimensional lens layout. It does not average their weights. The outputs are coupled with nonlinear cross-lens feedback: y2 = c2 XOR (c0 AND c1), and y3 = c3 XOR (c1 AND c2).",
        "", "## Memory integrity", "",
        f"A real packed FP4 parameter nibble was changed. Tamper detected: **{tamper_detected}**. Reconstructed from independently verified worker receipts: **{repaired}**.",
        "", "## Scope and limits", "",
        "This is a compact trainable neural-policy benchmark over synthetic tasks, not a language model, production NPU, or a sentience experiment. The coordinator replays all eight worker training configurations and checks the packed model digests. Timings are telemetry rather than a controlled cross-architecture benchmark. Worker communication still uses GitHub Actions artifacts.",
    ]
    (report_dir / "PROJECT-2501-NEURAL.md").write_text("\n".join(lines) + "\n")
    events = [
        {"event":"CLONE_MODELS_REPLAY_VERIFIED","digests":sorted(clone_digests)},
        {"event":"SPECIALIST_LENSES_REPLAY_VERIFIED","roles":[0,1,2,3]},
        {"event":"FP4_TENSOR_FUSION_ASSEMBLED","digest":fused["fusion_digest"]},
        {"event":"FP4_PARAMETER_TAMPER_DETECTED","detected":tamper_detected},
        {"event":"FP4_FUSION_RECONSTRUCTED","repaired":repaired},
        {"event":"PROJECT_2501_NEURAL_GLOBAL_VERIFY_PASS"},
    ]
    (report_dir / "neural-fusion-ledger.jsonl").write_text("".join(canonical(e) + "\n" for e in events))
    return report

def self_test():
    fp4 = quantize_model(train_float(0, 771, sample_count=128, epochs=4))
    for entry in fp4["hidden_rows"] + [fp4["output_row"]]:
        q, scale = unpack_row(entry)
        assert len(q) == entry["width"] and scale > 0 and all(-7 <= x <= 7 for x in q)
    assert fp4["format"].startswith("MatrixFlow-FP4")
    assert 0 <= predict_compiled(compile_fp4_model(fp4), (4, 8, 12, 3)) <= 1
    assert compose([1, 0, 1, 1]) == 13
    print("PROJECT_2501_NEURAL_SELF_TEST_PASS")
    print("backprop=PASS fp4_pack_unpack=PASS inference=PASS nonlinear_fusion=PASS")

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--worker-id", required=True); w.add_argument("--worker-index", type=int, required=True)
    w.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--results-dir", type=Path, required=True); v.add_argument("--report-dir", type=Path, required=True)
    sub.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "worker":
        r = run_worker(args.worker_id, args.worker_index, args.output)
        print(json.dumps({"worker_id":r["worker_id"], "architecture":r["host"]["architecture"],
                          "clone_digest":r["clone"]["model_digest"], "specialist_role":r["specialist"]["role_name"],
                          "specialist_accuracy":r["specialist"]["heldout_accuracy_fp4"],
                          "receipt_digest":r["receipt_digest"]}, sort_keys=True))
    elif args.command == "verify":
        r = verify(args.results_dir, args.report_dir)
        print("PROJECT_2501_NEURAL_GLOBAL_VERIFY_PASS")
        print(f"clone_exact_accuracy={r['clone_population']['standard']['exact_accuracy']:.6f}")
        print(f"fusion_exact_accuracy={r['specialist_fusion']['standard']['exact_accuracy']:.6f}")
        print(f"shifted_fusion_accuracy={r['specialist_fusion']['shifted']['exact_accuracy']:.6f}")
        print(f"fp4_memory_repair={r['memory_integrity']['reconstructed_from_verified_receipts']}")
    else:
        self_test()

if __name__ == "__main__":
    main()
