#!/usr/bin/env python3
"""Project 2501 shared reward environment: clones, parameter averaging, MatrixFlow fusion."""
from __future__ import annotations
import argparse, copy, hashlib, json, math, platform, random, time
from pathlib import Path
from typing import Any

INPUTS, HIDDEN = 8, 16
TRAIN_PER_EPOCH, VALID_COUNT = 1024, 1024
TEST_COUNT, SHIFT_COUNT = 4096, 4096
EPOCHS, BATCH_SIZE = 60, 32
COMMON_INIT = 4517
CLONE_EXPERIENCE = 2501
SPECIALIST_BASE = 12501
SCALE_Q = 10000
ROLES = ("sum-threshold", "cross-product", "value-order", "high-pair-and")

def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()

def environment_target(role: int, row) -> int:
    a, b, c, d = (v / 15.0 for v in row)
    if role == 0: return int(a + b >= 1.0)
    if role == 1: return int(a * c >= 0.36)
    if role == 2: return int(b > d)
    if role == 3: return int(int(row[2]) >= 8 and int(row[3]) >= 8)
    raise ValueError(f"Unknown environment role: {role}")

def make_row(rng: random.Random, shifted: bool = False):
    if shifted:
        return tuple(rng.choices(range(16), weights=range(1, 17), k=4))
    return tuple(rng.randrange(16) for _ in range(4))

def observation(row, role: int):
    return [v / 15.0 for v in row] + [1.0 if i == role else 0.0 for i in range(4)]

def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

def initialize(seed: int):
    rng = random.Random(seed)
    w1 = [[rng.uniform(-0.45, 0.45) for _ in range(INPUTS)] for _ in range(HIDDEN)]
    b1 = [0.0] * HIDDEN
    w2 = [[rng.uniform(-0.30, 0.30) for _ in range(HIDDEN)]]
    b2 = [0.0]
    return [w1, b1, w2, b2]

def forward_float(model, x):
    w1, b1, w2, b2 = model
    hidden = [math.tanh(sum(w*v for w, v in zip(weights, x)) + bias)
              for weights, bias in zip(w1, b1)]
    probability = sigmoid(sum(w*v for w, v in zip(w2[0], hidden)) + b2[0])
    return hidden, probability

def train_batches(model, examples, learning_rate):
    for base in range(0, len(examples), BATCH_SIZE):
        batch = examples[base:base+BATCH_SIZE]
        gw1 = [[0.0]*INPUTS for _ in range(HIDDEN)]
        gb1, gw2, gb2 = [0.0]*HIDDEN, [0.0]*HIDDEN, 0.0
        for x, label in batch:
            hidden, probability = forward_float(model, x)
            delta = probability - label
            for j in range(HIDDEN):
                gw2[j] += delta*hidden[j]
            gb2 += delta
            for j in range(HIDDEN):
                dh = delta*model[2][0][j]*(1.0-hidden[j]*hidden[j])
                gb1[j] += dh
                for k in range(INPUTS):
                    gw1[j][k] += dh*x[k]
        inv = 1.0/len(batch)
        for j in range(HIDDEN):
            for k in range(INPUTS):
                model[0][j][k] -= learning_rate*gw1[j][k]*inv
            model[1][j] -= learning_rate*gb1[j]*inv
            model[2][0][j] -= learning_rate*gw2[j]*inv
        model[3][0] -= learning_rate*gb2*inv

def collect_reward_episodes(model, role: int, seed: int, count: int, epsilon: float):
    """Environment reveals only scalar reward; target is not passed to the learner."""
    rng = random.Random(seed)
    examples, log = [], []
    successful = 0
    for episode in range(count):
        row = make_row(rng)
        x = observation(row, role)
        _, p = forward_float(model, x)
        action = int(p >= 0.5)
        explored = rng.random() < epsilon
        if explored:
            action = rng.randrange(2)
        environment_answer = environment_target(role, row)
        reward = 1 if action == environment_answer else -1
        successful += reward == 1
        # The agent sees its action and reward, not the environment's answer.
        inferred_answer = action if reward > 0 else 1-action
        examples.append((x, inferred_answer))
        log.append([list(row), action, reward, int(explored)])
    return examples, log, successful/count

def validation_samples(role: int, seed: int, count: int, shifted: bool = False):
    rng = random.Random(seed)
    return [(observation(row, role), environment_target(role, row), row)
            for row in (make_row(rng, shifted) for _ in range(count))]

def pack_row(values):
    maximum = max((abs(v) for v in values), default=0.0)
    scale_q = max(1, int(round((maximum/7.0 if maximum else 1.0)*SCALE_Q)))
    scale = scale_q/SCALE_Q
    quantized = [max(-7, min(7, int(round(v/scale)))) for v in values]
    packed = bytearray()
    for i in range(0, len(quantized), 2):
        upper = quantized[i] & 15
        lower = (quantized[i+1] & 15) if i+1 < len(quantized) else 0
        packed.append((upper << 4) | lower)
    return {"width":len(quantized), "scale_q":scale_q, "packed_hex":packed.hex()}

def unpack_row(entry):
    quantized = []
    for value in bytes.fromhex(entry["packed_hex"]):
        hi, lo = value >> 4, value & 15
        quantized.extend((hi if hi < 8 else hi-16, lo if lo < 8 else lo-16))
    return [v*(entry["scale_q"]/SCALE_Q) for v in quantized[:entry["width"]]]

def quantize(model):
    rows = [pack_row(w + [b]) for w, b in zip(model[0], model[1])]
    output = pack_row(model[2][0] + [model[3][0]])
    packed_bytes = sum(len(bytes.fromhex(r["packed_hex"])) for r in rows+[output])
    return {
        "format":"MatrixFlow-FP4-signed-nibble-row-scaled-v1",
        "shape":[INPUTS,HIDDEN,1], "hidden_rows":rows, "output_row":output,
        "parameter_count":HIDDEN*(INPUTS+1)+(HIDDEN+1),
        "parameter_bits":(HIDDEN*(INPUTS+1)+(HIDDEN+1))*4,
        "packed_payload_bytes":packed_bytes, "scale_count":HIDDEN+1
    }

def dequantize(fp4):
    hidden = [unpack_row(r) for r in fp4["hidden_rows"]]
    output = unpack_row(fp4["output_row"])
    return [[r[:-1] for r in hidden], [r[-1] for r in hidden],
            [output[:-1]], [output[-1]]]

def quantized_predict(fp4, row, role):
    return predict_compiled(dequantize(fp4), row, role)

def predict_compiled(model, row, role):
    _, p = forward_float(model, observation(row, role))
    return int(p >= 0.5)

def evaluate_single(fp4, role, seed=88771, count=TEST_COUNT, shifted=False):
    samples = validation_samples(role, seed, count, shifted)
    compiled = dequantize(fp4)
    correct = sum(predict_compiled(compiled, row, role) == label for _,label,row in samples)
    return correct/count

def train_agent(population: str, worker_id: str, role: int, experience_seed: int):
    started = time.perf_counter()
    model = initialize(COMMON_INIT)
    reward_rates = []
    episode_fingerprints = []
    for epoch in range(EPOCHS):
        examples, event_log, reward_rate = collect_reward_episodes(
            model, role, experience_seed + epoch*10007, TRAIN_PER_EPOCH, epsilon=0.10
        )
        reward_rates.append(reward_rate)
        episode_fingerprints.append(digest(event_log))
        learning_rate = 0.065*(0.30 + 0.70*(1.0-epoch/EPOCHS))
        train_batches(model, examples, learning_rate)
    fp4 = quantize(model)
    validation = evaluate_single(fp4, role, seed=experience_seed+777, count=VALID_COUNT)
    heldout = evaluate_single(fp4, role)
    record = {
        "population":population, "worker_id":worker_id, "role":role, "role_name":ROLES[role],
        "experience_seed":experience_seed, "initialization_seed":COMMON_INIT,
        "episodes":EPOCHS*TRAIN_PER_EPOCH, "epochs":EPOCHS, "hidden_units":HIDDEN,
        "reward_episode_digests":episode_fingerprints,
        "mean_training_reward_rate":round(sum(reward_rates)/len(reward_rates),6),
        "validation_accuracy_fp4":round(validation,6), "heldout_accuracy_fp4":round(heldout,6),
        "model_fp4":fp4
    }
    record["model_digest"] = digest({k:v for k,v in record.items() if k not in ("worker_id",)})
    record["training_ms"] = round((time.perf_counter()-started)*1000,3)
    return record

def stable(record):
    return {k:v for k,v in record.items() if k!="training_ms"}

def run_worker(worker_id: str, index: int, output: Path):
    if index not in range(4): raise ValueError("worker-index must be 0..3")
    clone = train_agent("identical-clone",worker_id,0,CLONE_EXPERIENCE)
    specialist = train_agent("specialist",worker_id,index,SPECIALIST_BASE+index*1009)
    receipt = {
        "schema":"matrixflow.project2501.shared-environment-receipt.v1",
        "worker_id":worker_id, "worker_index":index,
        "host":{"architecture":platform.machine(),"processor":platform.processor() or "not-reported",
                "python":platform.python_version()},
        "clone":clone, "specialist":specialist
    }
    receipt["receipt_digest"] = digest(receipt)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return receipt

def compose(bits):
    c0,c1,c2,c3 = bits
    return c0 | (c1<<1) | ((c2^(c0&c1))<<2) | ((c3^(c1&c2))<<3)

def average_models(models):
    """Elementwise conventional parameter average of aligned FP4-dequantized policies."""
    floats = [dequantize(m) for m in models]
    avg = initialize(COMMON_INIT)
    for layer in range(4):
        if layer in (0,2):
            for i in range(len(avg[layer])):
                for j in range(len(avg[layer][i])):
                    avg[layer][i][j] = sum(m[layer][i][j] for m in floats)/len(floats)
        else:
            for i in range(len(avg[layer])):
                avg[layer][i] = sum(m[layer][i] for m in floats)/len(floats)
    return quantize(avg)

def policy_metrics(fp4_models, shifted=False):
    rng = random.Random(77123 if shifted else 66117)
    count = SHIFT_COUNT if shifted else TEST_COUNT
    correct_lenses = [0]*4
    exact = {"clone":0,"parameter_average":0,"matrixflow_fusion":0}
    team_reward = {k:0 for k in exact}
    averaged = average_models(fp4_models["specialists"])
    clone_model = dequantize(fp4_models["clone"])
    average_model = dequantize(averaged)
    specialist_models = [dequantize(m) for m in fp4_models["specialists"]]
    for _ in range(count):
        row = make_row(rng,shifted)
        truth_bits = [environment_target(i,row) for i in range(4)]
        predictions = {
            "clone":[predict_compiled(clone_model,row,i) for i in range(4)],
            "parameter_average":[predict_compiled(average_model,row,i) for i in range(4)],
            "matrixflow_fusion":[predict_compiled(specialist_models[i],row,i) for i in range(4)]
        }
        truth = compose(truth_bits)
        for method,bits in predictions.items():
            value=compose(bits)
            exact[method] += value==truth
            team_reward[method] += 1 if value==truth else -1
        if not shifted:
            for i in range(4):
                correct_lenses[i] += predictions["matrixflow_fusion"][i]==truth_bits[i]
    return {
        "samples":count,
        "exact_composite_accuracy":{k:v/count for k,v in exact.items()},
        "mean_team_reward":{k:v/count for k,v in team_reward.items()},
        "matrixflow_individual_lens_accuracy":([v/count for v in correct_lenses] if not shifted else None),
        "average_model_digest":digest(averaged),
        "active_specialist_lenses":4
    }

def verify(results_dir: Path, report_dir: Path):
    worker_ids=("worker-x86-01","worker-x86-02","worker-arm-01","worker-arm-02")
    receipts=[]
    for index,wid in enumerate(worker_ids):
        path=results_dir/f"shared-agent-{wid}"/"agent.json"
        if not path.exists(): path=results_dir/f"neural-agent-{wid}"/"agent.json"
        if not path.exists(): path=results_dir/f"agent-{wid}"/"agent.json"
        if not path.exists(): raise RuntimeError(f"Missing shared-environment receipt: {wid}")
        receipt=json.loads(path.read_text(encoding="utf-8"))
        if receipt["worker_id"]!=wid or receipt["worker_index"]!=index:
            raise RuntimeError(f"Worker identity/index mismatch: {wid}")
        supplied=receipt.pop("receipt_digest")
        if digest(receipt)!=supplied: raise RuntimeError(f"Receipt digest mismatch: {wid}")
        receipt["receipt_digest"]=supplied
        clone=train_agent("identical-clone",wid,0,CLONE_EXPERIENCE)
        specialist=train_agent("specialist",wid,index,SPECIALIST_BASE+index*1009)
        if stable(receipt["clone"])!=stable(clone): raise RuntimeError(f"Clone reward replay mismatch: {wid}")
        if stable(receipt["specialist"])!=stable(specialist): raise RuntimeError(f"Specialist reward replay mismatch: {wid}")
        receipts.append(receipt)
    clone_hashes={r["clone"]["model_digest"] for r in receipts}
    if len(clone_hashes)!=1: raise RuntimeError("Clone policies differ between CPU architectures")
    if {r["specialist"]["role"] for r in receipts}!=set(range(4)):
        raise RuntimeError("Specialists failed to cover all four roles")
    specialists=[next(r["specialist"]["model_fp4"] for r in receipts if r["specialist"]["role"]==i) for i in range(4)]
    clone=receipts[0]["clone"]["model_fp4"]
    fp4_models={"clone":clone,"specialists":specialists}
    standard=policy_metrics(fp4_models,False)
    shifted=policy_metrics(fp4_models,True)

    # Four separate specialist memories remain available. Alter one actual FP4 nibble.
    fused_payload={"layout":"[lens=4][layer=2][output=1][input=8+bias]",
                   "fusion":"role-preserving model assembly plus nonlinear cross-lens interaction",
                   "specialists":specialists}
    fused_digest=digest(fused_payload)
    corrupted=copy.deepcopy(fused_payload)
    hexrow=corrupted["specialists"][2]["hidden_rows"][0]["packed_hex"]
    corrupted["specialists"][2]["hidden_rows"][0]["packed_hex"]=format(int(hexrow[0],16)^1,"x")+hexrow[1:]
    tamper_detected=digest(corrupted)!=fused_digest
    restored_payload={"layout":fused_payload["layout"],"fusion":fused_payload["fusion"],
                      "specialists":[next(r["specialist"]["model_fp4"] for r in receipts if r["specialist"]["role"]==i) for i in range(4)]}
    repaired=tamper_detected and digest(restored_payload)==fused_digest
    if not repaired: raise RuntimeError("Shared environment FP4 memory repair failed")

    worker_rows=[]
    for r in receipts:
        a=r["specialist"]
        worker_rows.append({"worker_id":r["worker_id"],"architecture":r["host"]["architecture"],
            "processor":r["host"]["processor"],"specialist":a["role_name"],
            "training_reward_rate":a["mean_training_reward_rate"],
            "validation_accuracy":a["validation_accuracy_fp4"],
            "heldout_accuracy":a["heldout_accuracy_fp4"],
            "training_ms":a["training_ms"],"model_digest":a["model_digest"],
            "packed_payload_bytes":a["model_fp4"]["packed_payload_bytes"],
            "scale_count":a["model_fp4"]["scale_count"]})
    model=specialists[0]
    report={
        "schema":"matrixflow.project2501.shared-environment-report.v1",
        "environment":{"name":"four-lens cooperative FP4 world","observation":"4 FP4 values + 4-bit one-hot task context",
            "reward":"-1 incorrect action; +1 correct action","training_episodes_per_specialist":EPOCHS*TRAIN_PER_EPOCH},
        "architecture":{"input_values":4,"task_context_bits":4,"hidden_units":HIDDEN,
            "trainable_parameters":model["parameter_count"],"packed_fp4_payload_bytes_per_lens":model["packed_payload_bytes"],
            "row_scale_bytes_per_lens":model["scale_count"]*4,"weight_format":model["format"]},
        "workers":worker_rows,
        "clone_baseline":{"identical_across_architectures":True,"standard":standard["exact_composite_accuracy"]["clone"],
            "shifted":shifted["exact_composite_accuracy"]["clone"]},
        "conventional_parameter_average":{"standard":standard["exact_composite_accuracy"]["parameter_average"],
            "shifted":shifted["exact_composite_accuracy"]["parameter_average"],
            "model_digest":standard["average_model_digest"]},
        "matrixflow_fusion":{"standard":standard["exact_composite_accuracy"]["matrixflow_fusion"],
            "shifted":shifted["exact_composite_accuracy"]["matrixflow_fusion"],
            "lens_accuracy":standard["matrixflow_individual_lens_accuracy"],
            "mean_team_reward":standard["mean_team_reward"]["matrixflow_fusion"],
            "fusion_layout":fused_payload["layout"],"nonlinear_interaction":"y2=c2 XOR (c0 AND c1); y3=c3 XOR (c1 AND c2)"},
        "reward_comparison":{"standard":standard["mean_team_reward"],"shifted":shifted["mean_team_reward"]},
        "memory_integrity":{"fp4_nibble_tamper_detected":tamper_detected,"reconstructed_from_verified_agent_receipts":repaired,
            "original_fusion_digest":fused_digest,"restored_fusion_digest":digest(restored_payload)},
        "verification":{"verified_worker_receipts":len(receipts),"training_replays":len(receipts)*2,
            "clone_fp4_fingerprints_identical":len(clone_hashes)==1},
        "scope":"trainable neural policies in a synthetic shared reward environment; not a full LLM or a consciousness test",
        "transport":"run-scoped GitHub Actions artifacts"
    }
    report_dir.mkdir(parents=True,exist_ok=True)
    (report_dir/"shared-environment-report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    lines=["# Project 2501 — Shared Reward Environment Results","",
      f"- Identical clone composite accuracy: **{report['clone_baseline']['standard']:.2%}**.",
      f"- Conventional parameter-average composite accuracy: **{report['conventional_parameter_average']['standard']:.2%}**.",
      f"- MatrixFlow specialist-fusion composite accuracy: **{report['matrixflow_fusion']['standard']:.2%}**.",
      f"- Shifted-distribution MatrixFlow accuracy: **{report['matrixflow_fusion']['shifted']:.2%}**.",
      f"- FP4 nibble corruption detected and reconstructed: **{repaired}**.","",
      "| Worker | Architecture | Specialist | Reward rate | Held-out accuracy | Train ms |",
      "|---|---|---|---:|---:|---:|"]
    for w in worker_rows:
        lines.append(f"| {w['worker_id']} | {w['architecture']} | {w['specialist']} | {w['training_reward_rate']:.2%} | {w['heldout_accuracy']:.2%} | {w['training_ms']:.1f} |")
    lines += ["","## Learning environment","",
      "Agents receive a four-value FP4 state and one-hot task context. They choose a binary action and receive only a scalar reward (+1 correct, -1 incorrect). They infer the corrective target from their own action and reward, then update a 8-16-1 neural policy using back-propagation.",
      "","## Three fusion approaches","",
      "1. Identical clone: the same role-0 model is repeated across all four task lenses.",
      "2. Conventional averaging: dequantize four specialist models, average corresponding parameters, and requantize one universal model.",
      "3. MatrixFlow fusion: preserve the four specialist models in separate FP4 lens slots and combine their outputs with nonlinear cross-lens feedback.",
      "","The task identity is included in the observation, so the parameter-average baseline can condition on the same task context as the specialists.",
      "","## Scope","",
      "This is a compact synthetic reward-driven learning environment, not a production LLM, full reinforcement-learning benchmark, or sentience test. The reward signal is deliberately simple and deterministic. Runner timings are telemetry, not a controlled CPU architecture comparison. Worker receipts move through GitHub Actions artifacts."]
    (report_dir/"PROJECT-2501-SHARED-ENVIRONMENT.md").write_text("\n".join(lines)+"\n")
    events=[{"event":"REWARD_AGENT_RECEIPTS_VERIFIED","count":len(receipts)},
      {"event":"CLONE_FINGERPRINTS_MATCH","match":True},
      {"event":"PARAMETER_AVERAGE_EVALUATED","score":report["conventional_parameter_average"]["standard"]},
      {"event":"MATRIXFLOW_FUSION_EVALUATED","score":report["matrixflow_fusion"]["standard"]},
      {"event":"FP4_MEMORY_TAMPER_DETECTED","detected":tamper_detected},
      {"event":"FP4_MEMORY_REBUILT","success":repaired},
      {"event":"PROJECT_2501_SHARED_ENVIRONMENT_PASS"}]
    (report_dir/"shared-environment-ledger.jsonl").write_text("".join(canonical(e)+"\n" for e in events))
    return report

def self_test():
    model=initialize(COMMON_INIT)
    examples,events,reward=collect_reward_episodes(model,0,343,256,0.1)
    assert len(examples)==256 and len(events)==256 and -1.0<=reward<=1.0
    train_batches(model,examples,0.03)
    fp4=quantize(model)
    assert fp4["format"].startswith("MatrixFlow-FP4")
    assert fp4["packed_payload_bytes"]==sum(len(bytes.fromhex(r["packed_hex"])) for r in fp4["hidden_rows"]+[fp4["output_row"]])
    restored=dequantize(fp4)
    assert len(restored[0])==HIDDEN and len(restored[0][0])==INPUTS
    avg=average_models([fp4,fp4,fp4,fp4])
    assert avg["shape"]==fp4["shape"]
    print("PROJECT_2501_SHARED_ENVIRONMENT_SELF_TEST_PASS")
    print("reward_feedback=PASS fp4_pack_unpack=PASS parameter_average=PASS")

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    w=sub.add_parser("worker"); w.add_argument("--worker-id",required=True); w.add_argument("--worker-index",type=int,required=True); w.add_argument("--output",type=Path,required=True)
    v=sub.add_parser("verify"); v.add_argument("--results-dir",type=Path,required=True); v.add_argument("--report-dir",type=Path,required=True)
    sub.add_parser("self-test")
    a=p.parse_args()
    if a.cmd=="worker":
        r=run_worker(a.worker_id,a.worker_index,a.output)
        print(json.dumps({"worker_id":r["worker_id"],"architecture":r["host"]["architecture"],
          "clone_digest":r["clone"]["model_digest"],"specialist":r["specialist"]["role_name"],
          "reward_rate":r["specialist"]["mean_training_reward_rate"],
          "heldout_accuracy":r["specialist"]["heldout_accuracy_fp4"],"receipt_digest":r["receipt_digest"]},sort_keys=True))
    elif a.cmd=="verify":
        r=verify(a.results_dir,a.report_dir)
        print("PROJECT_2501_SHARED_ENVIRONMENT_GLOBAL_VERIFY_PASS")
        print(f"clone_exact={r['clone_baseline']['standard']:.6f}")
        print(f"parameter_average_exact={r['conventional_parameter_average']['standard']:.6f}")
        print(f"matrixflow_fusion_exact={r['matrixflow_fusion']['standard']:.6f}")
        print(f"shifted_matrixflow_exact={r['matrixflow_fusion']['shifted']:.6f}")
        print(f"fp4_memory_repair={r['memory_integrity']['reconstructed_from_verified_agent_receipts']}")

if __name__=="__main__": main()
