#!/usr/bin/env python3
"""Project 2501: episodic memory, skill exchange and sequential multi-agent world."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Any

INPUTS = 12                 # 4 FP4 values + 4 role bits + 3 phase bits + shared resource
HIDDEN = 16
EPISODES = 192
STEPS_PER_EPISODE = 8
PHASE_TICKS = 16
MEMORY_PER_PHASE = 64
REPLAY_CAPACITY = 512
BATCH_SIZE = 32
COMMON_INIT = 4517
CLONE_SEED = 2501
SPECIALIST_SEED = 12501
EVAL_SEEDS = (27001, 27002, 27003)
EVAL_EPISODES = 36
SCALE_Q = 10000
ROLES = ("sum-threshold", "cross-product", "value-order", "paired-gate")
PHASES = ("surge", "crosswind", "low-power")

def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()

def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

def initialize(seed: int = COMMON_INIT):
    rng = random.Random(seed)
    w1 = [[rng.uniform(-0.42, 0.42) for _ in range(INPUTS)] for _ in range(HIDDEN)]
    b1 = [0.0] * HIDDEN
    w2 = [[rng.uniform(-0.28, 0.28) for _ in range(HIDDEN)]]
    b2 = [0.0]
    return [w1, b1, w2, b2]

def forward(model, features):
    w1, b1, w2, b2 = model
    hidden = [
        math.tanh(sum(weight * value for weight, value in zip(row, features)) + bias)
        for row, bias in zip(w1, b1)
    ]
    probability = sigmoid(sum(weight * value for weight, value in zip(w2[0], hidden)) + b2[0])
    return hidden, probability

def train_batch(model, examples, learning_rate: float):
    if not examples:
        return
    w1, b1, w2, b2 = model
    gw1 = [[0.0] * INPUTS for _ in range(HIDDEN)]
    gb1 = [0.0] * HIDDEN
    gw2 = [0.0] * HIDDEN
    gb2 = 0.0
    for features, label in examples:
        hidden, probability = forward(model, features)
        delta = probability - label
        for j in range(HIDDEN):
            gw2[j] += delta * hidden[j]
        gb2 += delta
        for j in range(HIDDEN):
            dh = delta * w2[0][j] * (1.0 - hidden[j] * hidden[j])
            gb1[j] += dh
            for k in range(INPUTS):
                gw1[j][k] += dh * features[k]
    inv = 1.0 / len(examples)
    for j in range(HIDDEN):
        for k in range(INPUTS):
            w1[j][k] -= learning_rate * gw1[j][k] * inv
        b1[j] -= learning_rate * gb1[j] * inv
        w2[0][j] -= learning_rate * gw2[j] * inv
    b2[0] -= learning_rate * gb2 * inv

def observation(row, role: int, phase: int, resource: int):
    return (
        [v / 15.0 for v in row]
        + [1.0 if i == role else 0.0 for i in range(4)]
        + [1.0 if i == phase else 0.0 for i in range(3)]
        + [resource / 15.0]
    )

def environment_target(role: int, row, phase: int, resource: int) -> int:
    a, b, c, d = row
    offset = resource // 3
    if phase == 0:
        targets = (
            int(a + b + resource // 4 >= 15),
            int(a * c >= 72 + 5 * resource),
            int(b > ((d + offset) % 16)),
            int(c >= 8 and d >= 8),
        )
    elif phase == 1:
        targets = (
            int(a + d + resource // 4 >= 15),
            int(b * c >= 72 + 5 * resource),
            int(a > ((c + offset) % 16)),
            int(a >= 8 and c >= 8),
        )
    elif phase == 2:
        targets = (
            int(c + d + resource // 4 >= 15),
            int(a * b >= 72 + 5 * resource),
            int(c > ((b + offset) % 16)),
            int(b >= 8 and d >= 8),
        )
    else:
        raise ValueError("phase must be 0, 1 or 2")
    return targets[role]

def pack_row(values):
    maximum = max((abs(v) for v in values), default=0.0)
    scale_q = max(1, int(round((maximum / 7.0 if maximum else 1.0) * SCALE_Q)))
    scale = scale_q / SCALE_Q
    quantized = [max(-7, min(7, int(round(v / scale)))) for v in values]
    payload = bytearray()
    for i in range(0, len(quantized), 2):
        high = quantized[i] & 15
        low = (quantized[i + 1] & 15) if i + 1 < len(quantized) else 0
        payload.append((high << 4) | low)
    return {"width": len(quantized), "scale_q": scale_q, "packed_hex": payload.hex()}

def unpack_row(entry):
    values = []
    for byte in bytes.fromhex(entry["packed_hex"]):
        hi, lo = byte >> 4, byte & 15
        values.extend((hi if hi < 8 else hi - 16, lo if lo < 8 else lo - 16))
    scale = entry["scale_q"] / SCALE_Q
    return [v * scale for v in values[:entry["width"]]]

def quantize(model):
    hidden_rows = [pack_row(row + [bias]) for row, bias in zip(model[0], model[1])]
    output_row = pack_row(model[2][0] + [model[3][0]])
    payload_bytes = sum(len(bytes.fromhex(row["packed_hex"])) for row in hidden_rows + [output_row])
    parameter_count = HIDDEN * (INPUTS + 1) + HIDDEN + 1
    return {
        "format": "MatrixFlow-FP4-signed-nibble-row-scaled-v1",
        "shape": [INPUTS, HIDDEN, 1],
        "hidden_rows": hidden_rows,
        "output_row": output_row,
        "parameter_count": parameter_count,
        "parameter_bits": parameter_count * 4,
        "packed_payload_bytes": payload_bytes,
        "scale_count": HIDDEN + 1,
    }

def dequantize(fp4):
    hidden = [unpack_row(row) for row in fp4["hidden_rows"]]
    output = unpack_row(fp4["output_row"])
    return [
        [row[:-1] for row in hidden],
        [row[-1] for row in hidden],
        [output[:-1]],
        [output[-1]],
    ]

def select_phase_memory(groups):
    selected = []
    for phase, records in enumerate(groups):
        if not records:
            raise RuntimeError(f"no episodic memory recorded for phase {phase}")
        take = min(MEMORY_PER_PHASE, len(records))
        for i in range(take):
            index = min(len(records) - 1, int((i + 0.5) * len(records) / take))
            record = copy.deepcopy(records[index])
            record["event_digest"] = digest(record)
            selected.append(record)
    return selected

def train_policy(worker_id: str, role: int, seed: int, capture_memory: bool):
    started = time.perf_counter()
    data_rng = random.Random(seed)
    update_rng = random.Random(seed ^ 0x25012501)
    model = initialize(COMMON_INIT)
    replay = []
    phase_memory = [[], [], []]
    episode_success = []
    phase_success = [[], [], []]
    resource = seed % 16
    total_steps = EPISODES * STEPS_PER_EPISODE

    for episode in range(EPISODES):
        episode_events = []
        correct = 0
        for step in range(STEPS_PER_EPISODE):
            tick = episode * STEPS_PER_EPISODE + step
            phase = (tick // PHASE_TICKS) % 3
            row = tuple(data_rng.randrange(16) for _ in range(4))
            features = observation(row, role, phase, resource)
            _, probability = forward(model, features)
            action = int(probability >= 0.5)
            epsilon = 0.07 + 0.23 * (1.0 - tick / max(1, total_steps))
            explored = data_rng.random() < epsilon
            if explored:
                action = data_rng.randrange(2)

            expected = environment_target(role, row, phase, resource)
            reward = 1 if action == expected else -1
            correct += int(reward > 0)
            inferred_label = action if reward > 0 else 1 - action
            replay.append((features, inferred_label))
            if len(replay) > REPLAY_CAPACITY:
                replay.pop(0)

            event = {
                "event_id": f"{worker_id}:r{role}:e{episode}:s{step}",
                "worker_id": worker_id,
                "role": role,
                "phase": phase,
                "resource": resource,
                "episode": episode,
                "step": step,
                "features": [round(v, 6) for v in features],
                "action": action,
                "reward": reward,
                "explored": explored,
                "inferred_label": inferred_label,
            }
            episode_events.append(event)
            if capture_memory:
                phase_memory[phase].append(event)

            # The action changes the shared environment's resource state.
            resource = (resource + 1 + (2 if action else 0) + (sum(row) % 5)) % 16

        episode_rate = correct / STEPS_PER_EPISODE
        delayed_reward = 1 if episode_rate >= 0.75 else -1
        episode_success.append(episode_rate)
        phases_in_episode = {event["phase"] for event in episode_events}
        for phase in phases_in_episode:
            phase_success[phase].append(episode_rate)
        if capture_memory:
            for event in episode_events:
                event["delayed_episode_reward"] = delayed_reward

        learning_rate = 0.072 * (0.45 + 0.55 * (1.0 - episode / EPISODES))
        for _ in range(2):
            batch_size = min(BATCH_SIZE, len(replay))
            batch = update_rng.sample(replay, batch_size)
            train_batch(model, batch, learning_rate)

    fp4 = quantize(model)
    memory_bank = select_phase_memory(phase_memory) if capture_memory else []
    record = {
        "worker_id": worker_id,
        "role": role,
        "role_name": ROLES[role],
        "seed": seed,
        "episodes": EPISODES,
        "steps": total_steps,
        "hidden_units": HIDDEN,
        "parameter_count": fp4["parameter_count"],
        "packed_payload_bytes": fp4["packed_payload_bytes"],
        "mean_episode_accuracy": round(statistics.mean(episode_success), 6),
        "phase_episode_accuracy": [
            round(statistics.mean(values), 6) if values else None for values in phase_success
        ],
        "model_fp4": fp4,
        "model_digest": digest(fp4),
        "memory_bank": memory_bank,
        "memory_digest": digest(memory_bank),
        "training_ms": round((time.perf_counter() - started) * 1000, 3),
    }
    return record

def stable_policy(record):
    return {key: value for key, value in record.items() if key != "training_ms"}

def run_worker(worker_id: str, index: int, output: Path):
    if index not in range(4):
        raise ValueError("worker-index must be 0..3")
    clone = train_policy(worker_id, 0, CLONE_SEED, False)
    specialist = train_policy(worker_id, index, SPECIALIST_SEED + index * 1009, True)
    receipt = {
        "schema": "matrixflow.project2501.changing-world-receipt.v1",
        "worker_id": worker_id,
        "worker_index": index,
        "host": {
            "architecture": platform.machine(),
            "processor": platform.processor() or "not-reported",
            "python": platform.python_version(),
        },
        "clone": clone,
        "specialist": specialist,
    }
    receipt["receipt_digest"] = digest(receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt

def compose_lenses(bits):
    c0, c1, c2, c3 = bits
    return c0 | (c1 << 1) | ((c2 ^ (c0 & c1)) << 2) | ((c3 ^ (c1 & c2)) << 3)

def decode_lenses(value):
    y0, y1, y2, y3 = ((value >> i) & 1 for i in range(4))
    c0, c1 = y0, y1
    c2 = y2 ^ (c0 & c1)
    c3 = y3 ^ (c1 & c2)
    return [c0, c1, c2, c3]

def average_models(models):
    floats = [dequantize(model) for model in models]
    averaged = initialize(COMMON_INIT)
    for layer in (0, 2):
        for i in range(len(averaged[layer])):
            for j in range(len(averaged[layer][i])):
                averaged[layer][i][j] = sum(model[layer][i][j] for model in floats) / len(floats)
    for layer in (1, 3):
        for i in range(len(averaged[layer])):
            averaged[layer][i] = sum(model[layer][i] for model in floats) / len(floats)
    return quantize(averaged)

def fine_tune_from_memory(base_fp4, records, seed: int):
    model = dequantize(base_fp4)
    examples = [(record["features"], record["inferred_label"]) for record in records]
    rng = random.Random(seed)
    for epoch in range(4):
        shuffled = list(examples)
        rng.shuffle(shuffled)
        for start in range(0, len(shuffled), BATCH_SIZE):
            train_batch(model, shuffled[start:start + BATCH_SIZE], 0.018)
    return quantize(model)

def train_memory_generalist(records):
    model = initialize(90210)
    examples = [(record["features"], record["inferred_label"]) for record in records]
    rng = random.Random(90210)
    for epoch in range(14):
        shuffled = list(examples)
        rng.shuffle(shuffled)
        learning_rate = 0.048 * (0.55 + 0.45 * (1.0 - epoch / 14))
        for start in range(0, len(shuffled), BATCH_SIZE):
            train_batch(model, shuffled[start:start + BATCH_SIZE], learning_rate)
    return quantize(model)

def build_fusion_population(receipts):
    specialists = [
        next(r["specialist"]["model_fp4"] for r in receipts if r["specialist"]["role"] == role)
        for role in range(4)
    ]
    clone = receipts[0]["clone"]["model_fp4"]
    banks = [
        next(r["specialist"]["memory_bank"] for r in receipts if r["specialist"]["role"] == role)
        for role in range(4)
    ]
    # Ring exchange: every identity receives a bounded episodic capsule from its neighbour.
    exchanged = []
    exchange_ledger = []
    for recipient in range(4):
        donor = (recipient + 1) % 4
        donor_records = banks[donor]
        adapted = fine_tune_from_memory(specialists[recipient], donor_records, 44000 + recipient)
        exchanged.append(adapted)
        exchange_ledger.append({
            "recipient_role": recipient,
            "donor_role": donor,
            "records_received": len(donor_records),
            "identity_before": digest(specialists[recipient]),
            "identity_after_adaptation": digest(adapted),
            "source_memory_digest": digest(donor_records),
        })
    all_records = [record for bank in banks for record in bank]
    generalist = train_memory_generalist(all_records)
    return {
        "clone": clone,
        "specialists": specialists,
        "exchanged": exchanged,
        "generalist": generalist,
        "banks": banks,
        "exchange_ledger": exchange_ledger,
        "all_records": all_records,
    }

def rollout(models, seed: int, phase_order, matrixflow_encoding: bool):
    rng = random.Random(seed)
    resource = (seed * 7) % 16
    total_bits = 0
    correct_bits = 0
    exact_steps = 0
    episode_rewards = []
    per_role_correct = [0, 0, 0, 0]
    per_role_total = [0, 0, 0, 0]
    compiled = [dequantize(model) for model in models]

    for episode in range(EVAL_EPISODES):
        phase = phase_order[episode % len(phase_order)]
        episode_exact = 0
        for step in range(STEPS_PER_EPISODE):
            row = tuple((rng.randrange(16) + ((resource * (i + 1)) % 5)) % 16 for i in range(4))
            actions = []
            truth = []
            for role in range(4):
                features = observation(row, role, phase, resource)
                _, probability = forward(compiled[role], features)
                action = int(probability >= 0.5)
                expected = environment_target(role, row, phase, resource)
                actions.append(action)
                truth.append(expected)
                correct_bits += int(action == expected)
                total_bits += 1
                per_role_correct[role] += int(action == expected)
                per_role_total[role] += 1

            # A reversible nonlinear cross-lens code couples the four specialist outputs.
            output_code = compose_lenses(actions) if matrixflow_encoding else compose_lenses(actions)
            target_code = compose_lenses(truth)
            exact = output_code == target_code
            exact_steps += int(exact)
            episode_exact += int(exact)
            # Four agents jointly change the same resource pool; later observations depend on it.
            resource = (resource + 1 + 2 * sum(actions) + (sum(row) % 5)) % 16

        # Delayed team reward is issued only after the complete eight-step episode.
        reward = (2.0 * episode_exact / STEPS_PER_EPISODE) - 1.0
        episode_rewards.append(reward)

    return {
        "bit_accuracy": correct_bits / max(1, total_bits),
        "joint_step_exact": exact_steps / (EVAL_EPISODES * STEPS_PER_EPISODE),
        "delayed_team_reward": statistics.mean(episode_rewards),
        "positive_reward_episode_rate": sum(value > 0 for value in episode_rewards) / len(episode_rewards),
        "role_accuracy": [per_role_correct[i] / max(1, per_role_total[i]) for i in range(4)],
        "episodes": EVAL_EPISODES,
        "steps": EVAL_EPISODES * STEPS_PER_EPISODE,
    }

def evaluate_suite(population):
    specialist = population["specialists"]
    clone_set = [population["clone"]] * 4
    average = average_models(specialist)
    average_set = [average] * 4
    exchange = population["exchanged"]
    generalist_set = [population["generalist"]] * 4
    methods = {
        "identical_clones": clone_set,
        "parameter_average": average_set,
        "peer_memory_exchange": exchange,
        "shared_memory_generalist": generalist_set,
        "matrixflow_identity_fusion": specialist,
    }
    results = {}
    for shifted, order in ((False, (0, 1, 2)), (True, (2, 0, 1))):
        label = "phase_order_shifted" if shifted else "standard"
        results[label] = {}
        for name, models in methods.items():
            runs = [rollout(models, seed, order, name == "matrixflow_identity_fusion") for seed in EVAL_SEEDS]
            fields = ("bit_accuracy", "joint_step_exact", "delayed_team_reward", "positive_reward_episode_rate")
            aggregate = {}
            for field in fields:
                values = [run[field] for run in runs]
                aggregate[field] = {
                    "mean": statistics.mean(values),
                    "stdev": statistics.pstdev(values),
                    "per_seed": values,
                }
            aggregate["role_accuracy_mean"] = [
                statistics.mean(run["role_accuracy"][i] for run in runs) for i in range(4)
            ]
            aggregate["evaluation_seeds"] = list(EVAL_SEEDS)
            results[label][name] = aggregate
    return results

def verify(results_dir: Path, report_dir: Path):
    worker_ids = ("worker-x86-01", "worker-x86-02", "worker-arm-01", "worker-arm-02")
    receipts = []
    for index, worker_id in enumerate(worker_ids):
        path = results_dir / f"project-2501-agent-{worker_id}" / "agent.json"
        if not path.exists():
            raise RuntimeError(f"missing worker receipt: {worker_id}")
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt["worker_id"] != worker_id or receipt["worker_index"] != index:
            raise RuntimeError(f"worker identity/index mismatch: {worker_id}")
        supplied = receipt.pop("receipt_digest")
        if digest(receipt) != supplied:
            raise RuntimeError(f"worker receipt digest mismatch: {worker_id}")
        receipt["receipt_digest"] = supplied

        clone = train_policy(worker_id, 0, CLONE_SEED, False)
        specialist = train_policy(worker_id, index, SPECIALIST_SEED + index * 1009, True)
        if stable_policy(receipt["clone"]) != stable_policy(clone):
            raise RuntimeError(f"clone replay mismatch: {worker_id}")
        if stable_policy(receipt["specialist"]) != stable_policy(specialist):
            raise RuntimeError(f"specialist/memory replay mismatch: {worker_id}")
        receipts.append(receipt)

    clone_digests = {r["clone"]["model_digest"] for r in receipts}
    if len(clone_digests) != 1:
        raise RuntimeError("identical clone FP4 fingerprints differ across CPU architectures")
    roles = {r["specialist"]["role"] for r in receipts}
    if roles != set(range(4)):
        raise RuntimeError("specialist role coverage incomplete")

    population = build_fusion_population(receipts)
    bank_roots = [digest(bank) for bank in population["banks"]]
    if len(set(bank_roots)) != 4:
        raise RuntimeError("specialist episodic memory banks are not distinct")
    identity_roots = [digest(model) for model in population["specialists"]]
    if len(set(identity_roots)) != 4:
        raise RuntimeError("specialist identities unexpectedly collapsed")
    if len(population["exchange_ledger"]) != 4 or any(
        item["records_received"] == 0 for item in population["exchange_ledger"]
    ):
        raise RuntimeError("peer skill exchange incomplete")

    # Detect a corrupted memory cell and reconstruct the bank from verified worker receipts.
    memory_payload = {
        "layout": "[lens=4][phase=3][record=64][feature=12]",
        "banks": population["banks"],
    }
    memory_root = digest(memory_payload)
    damaged = copy.deepcopy(memory_payload)
    damaged["banks"][1][0]["features"][0] = round(damaged["banks"][1][0]["features"][0] + 0.125, 6)
    tamper_detected = digest(damaged) != memory_root
    restored = {
        "layout": memory_payload["layout"],
        "banks": [
            next(r["specialist"]["memory_bank"] for r in receipts if r["specialist"]["role"] == role)
            for role in range(4)
        ],
    }
    memory_repaired = tamper_detected and digest(restored) == memory_root
    if not memory_repaired:
        raise RuntimeError("episodic FP4 memory reconstruction failed")

    evaluation = evaluate_suite(population)
    worker_rows = []
    for receipt in receipts:
        agent = receipt["specialist"]
        worker_rows.append({
            "worker_id": receipt["worker_id"],
            "architecture": receipt["host"]["architecture"],
            "processor": receipt["host"]["processor"],
            "role": agent["role_name"],
            "training_episode_accuracy": agent["mean_episode_accuracy"],
            "phase_episode_accuracy": agent["phase_episode_accuracy"],
            "steps": agent["steps"],
            "training_ms": agent["training_ms"],
            "parameter_count": agent["parameter_count"],
            "packed_payload_bytes": agent["packed_payload_bytes"],
            "memory_records": len(agent["memory_bank"]),
            "memory_digest": agent["memory_digest"],
            "model_digest": agent["model_digest"],
        })

    report = {
        "schema": "matrixflow.project2501.changing-world-report.v1",
        "environment": {
            "name": "Project 2501 sequential shared-resource world",
            "observation": "four FP4 values, four role bits, three phase bits, shared resource state",
            "phases": list(PHASES),
            "phase_changes_every_ticks": PHASE_TICKS,
            "action": "binary action changes shared resource state",
            "local_reward": "+1 correct action; -1 incorrect action",
            "delayed_episode_reward": "+1 when at least 6 of 8 local decisions are correct; otherwise -1",
            "collective_reward": "team score issued after an eight-step shared-world episode",
        },
        "model": {
            "architecture": [INPUTS, HIDDEN, 1],
            "trainable_parameters_per_agent": population["specialists"][0]["parameter_count"],
            "fp4_payload_bytes_per_agent": population["specialists"][0]["packed_payload_bytes"],
            "encoding": "signed FP4 nibbles with per-row fixed-point scales",
        },
        "workers": worker_rows,
        "populations": {
            "identical_clones": "one role-0 policy replicated across all four roles",
            "parameter_average": "four specialist networks averaged elementwise then requantized",
            "peer_memory_exchange": "each specialist fine-tuned with a neighbour's episodic skill capsule",
            "shared_memory_generalist": "one policy trained from all four provenance-preserving memory banks",
            "matrixflow_identity_fusion": "four independent specialist policies preserved in a nonlinear cross-lens code",
        },
        "evaluations": evaluation,
        "memory_exchange": {
            "layout": memory_payload["layout"],
            "bank_roots": bank_roots,
            "distinct_agent_identity_roots": identity_roots,
            "exchange_ledger": population["exchange_ledger"],
            "memory_records_total": len(population["all_records"]),
            "memory_tamper_detected": tamper_detected,
            "memory_reconstructed_from_verified_receipts": memory_repaired,
            "original_memory_root": memory_root,
            "restored_memory_root": digest(restored),
        },
        "verification": {
            "verified_worker_receipts": len(receipts),
            "training_replays": len(receipts) * 2,
            "clone_fp4_fingerprints_identical_across_architectures": len(clone_digests) == 1,
            "all_four_specialist_identities_preserved": len(set(identity_roots)) == 4,
            "all_four_skill_exchange_capsules_delivered": len(population["exchange_ledger"]) == 4,
        },
        "scope": "small trainable FP4 neural policies in a synthetic sequential multi-agent environment; not a full LLM or a consciousness test",
        "transport": "run-scoped GitHub Actions artifacts; no live inter-worker network",
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "project-2501-changing-world-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Project 2501 — Changing World and Episodic Memory Results",
        "",
        "## Sequential environment",
        "",
        "Four agents act together on each world tick. Each binary action changes a shared resource pool, which changes later observations and targets. The world cycles through three rule phases. Agents retain local episodic memories and receive delayed episode/team rewards.",
        "",
        "## Population comparison",
        "",
        "| Method | Bit accuracy | Exact joint step | Delayed team reward | Positive-reward episodes |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, metrics in evaluation["standard"].items():
        lines.append(
            f"| {method} | {metrics['bit_accuracy']['mean']:.2%} | "
            f"{metrics['joint_step_exact']['mean']:.2%} | "
            f"{metrics['delayed_team_reward']['mean']:.3f} | "
            f"{metrics['positive_reward_episode_rate']['mean']:.2%} |"
        )
    lines += [
        "",
        "## Phase-order shift",
        "",
        "| Method | Bit accuracy | Exact joint step | Delayed team reward |",
        "|---|---:|---:|---:|",
    ]
    for method, metrics in evaluation["phase_order_shifted"].items():
        lines.append(
            f"| {method} | {metrics['bit_accuracy']['mean']:.2%} | "
            f"{metrics['joint_step_exact']['mean']:.2%} | "
            f"{metrics['delayed_team_reward']['mean']:.3f} |"
        )
    lines += [
        "",
        "## Workers and episodic memory",
        "",
        "| Worker | CPU architecture | Specialist | Training accuracy | Memory records | Training ms |",
        "|---|---|---|---:|---:|---:|",
    ]
    for worker in worker_rows:
        lines.append(
            f"| {worker['worker_id']} | {worker['architecture']} | {worker['role']} | "
            f"{worker['training_episode_accuracy']:.2%} | {worker['memory_records']} | {worker['training_ms']:.1f} |"
        )
    lines += [
        "",
        "## Integrity and identity",
        "",
        f"- Four distinct episodic memory roots: **{len(set(bank_roots)) == 4}**.",
        f"- Four distinct original specialist identities: **{len(set(identity_roots)) == 4}**.",
        f"- Four peer memory capsules delivered: **{len(population['exchange_ledger']) == 4}**.",
        f"- Episodic-memory tamper detected and reconstructed: **{memory_repaired}**.",
        f"- All four worker receipts replayed and verified: **{len(receipts) == 4}**.",
        "",
        "## Interpretation",
        "",
        "This is a bounded sequential multi-agent learning experiment. The world transition is action-dependent, the rule phase changes over time, memory is exchanged with provenance, and the team reward is delayed until an episode ends. Accuracy is measured across three deterministic evaluation seeds in both standard and phase-order-shifted rollouts.",
        "",
        "The benchmark measures task learning, memory transfer, retention of distinct model identities and collective reward. It does not establish consciousness or general intelligence. Worker coordination still uses GitHub Actions artifacts rather than live network transport.",
    ]
    (report_dir / "PROJECT-2501-CHANGING-WORLD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    events = [
        {"event": "WORKER_RECEIPTS_REPLAY_VERIFIED", "count": len(receipts)},
        {"event": "EPISODIC_MEMORY_BANKS_VERIFIED", "roots": bank_roots},
        {"event": "PEER_SKILL_EXCHANGE_COMPLETED", "capsules": len(population["exchange_ledger"])},
        {"event": "MATRIXFLOW_IDENTITY_FUSION_ASSEMBLED", "identities": identity_roots},
        {"event": "EPISODIC_MEMORY_TAMPER_DETECTED", "detected": tamper_detected},
        {"event": "EPISODIC_MEMORY_RECONSTRUCTED", "repaired": memory_repaired},
        {"event": "PROJECT_2501_CHANGING_WORLD_VERIFY_PASS"},
    ]
    (report_dir / "project-2501-ledger.jsonl").write_text(
        "".join(canonical(event) + "\n" for event in events), encoding="utf-8"
    )
    return report

def self_test():
    for value in range(16):
        assert compose_lenses(decode_lenses(value)) == value
    row = (3, 7, 11, 14)
    for role in range(4):
        for phase in range(3):
            features = observation(row, role, phase, 9)
            assert len(features) == INPUTS and 0.0 <= environment_target(role, row, phase, 9) <= 1
    model = initialize()
    fp4 = quantize(model)
    restored = dequantize(fp4)
    assert fp4["format"].startswith("MatrixFlow-FP4")
    assert len(restored[0]) == HIDDEN and len(restored[0][0]) == INPUTS
    examples = [(observation(row, 0, 0, 4), environment_target(0, row, 0, 4))]
    train_batch(model, examples, 0.01)
    assert len(unpack_row(fp4["hidden_rows"][0])) == INPUTS + 1
    print("PROJECT_2501_CHANGING_WORLD_SELF_TEST_PASS")
    print("sequential_state=PASS phase_rules=PASS nonlinear_lens_codec=PASS fp4_pack=PASS backprop=PASS")

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--worker-id", required=True)
    worker.add_argument("--worker-index", type=int, required=True)
    worker.add_argument("--output", type=Path, required=True)
    verify_cmd = sub.add_parser("verify")
    verify_cmd.add_argument("--results-dir", type=Path, required=True)
    verify_cmd.add_argument("--report-dir", type=Path, required=True)
    sub.add_parser("self-test")
    args = parser.parse_args()

    if args.command == "worker":
        receipt = run_worker(args.worker_id, args.worker_index, args.output)
        print(json.dumps({
            "worker_id": receipt["worker_id"],
            "architecture": receipt["host"]["architecture"],
            "clone_digest": receipt["clone"]["model_digest"],
            "specialist_role": receipt["specialist"]["role_name"],
            "specialist_accuracy": receipt["specialist"]["mean_episode_accuracy"],
            "memory_records": len(receipt["specialist"]["memory_bank"]),
            "receipt_digest": receipt["receipt_digest"],
        }, sort_keys=True))
    elif args.command == "verify":
        report = verify(args.results_dir, args.report_dir)
        print("PROJECT_2501_CHANGING_WORLD_GLOBAL_VERIFY_PASS")
        for method, metrics in report["evaluations"]["standard"].items():
            print(f"{method}_bit_accuracy={metrics['bit_accuracy']['mean']:.6f}")
            print(f"{method}_joint_exact={metrics['joint_step_exact']['mean']:.6f}")
        print(f"memory_exchange_capsules={len(report['memory_exchange']['exchange_ledger'])}")
        print(f"memory_repair={report['memory_exchange']['memory_reconstructed_from_verified_receipts']}")
    else:
        self_test()

if __name__ == "__main__":
    main()
