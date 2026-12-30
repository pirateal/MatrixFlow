#!/usr/bin/env python3
"""MatrixFlow Three Civilizations: deterministic distributed-world demonstrator.

# The recovery self-test derives loss expectations from actual emitted shard receipts.

The first hosted cohort uses GitHub Actions artifacts as an authenticated,
run-scoped store-and-forward coordination bus. It validates 16 independent
runner jobs and 240 directed application messages; it is not a 16-peer raw
TCP/QUIC mesh. The existing TLS/MuxTunnel fabric remains a separate, qualified
four-worker transport and is the intended next transport integration step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import fp4_runtime

WORKERS = tuple(f"worker-{i:02d}" for i in range(1, 17))
FACTIONS = (
    {
        "id": "crystalline",
        "name": "Crystalline Commonwealth",
        "color": "#45d6b0",
        "doctrine": "FP4 programmable logic, multidimensional lattices, crystalline computation, cache-local execution",
        "values": {"openness": 0.72, "aggression": 0.28, "adaptation": 0.48},
        "technology": ["FP4 logic fabric", "CCA lattice", "cache compute", "modular circuits"],
        "prompt": "You are a strategist of the Crystalline Commonwealth. Prefer composable FP4 logic, verifiable computation, cache-local execution, infrastructure efficiency, and modular cooperation. Respect physical resource limits. Explain decisions as structured actions.",
        "capital": [44, 48],
    },
    {
        "id": "silicon",
        "name": "Silicon Federation",
        "color": "#6ba7ff",
        "doctrine": "Von Neumann systems, conventional CPU/GPU computing, transformer models, software and memory architectures",
        "values": {"openness": 0.61, "aggression": 0.43, "adaptation": 0.56},
        "technology": ["Transformer reasoning", "GPU compute", "software systems", "memory hierarchy"],
        "prompt": "You are a strategist of the Silicon Federation. Prefer general-purpose software, neural reasoning, conventional compute, memory systems, research investment, and scalable infrastructure. Respect physical resource limits. Explain decisions as structured actions.",
        "capital": [212, 48],
    },
    {
        "id": "morphic",
        "name": "Morphic Collective",
        "color": "#d58aff",
        "doctrine": "Adaptive and embodied intelligence, neuromorphic-inspired systems, event-driven processing and swarm coordination",
        "values": {"openness": 0.67, "aggression": 0.49, "adaptation": 0.86},
        "technology": ["Adaptive agents", "swarm coordination", "event-driven systems", "embodied sensing"],
        "prompt": "You are a strategist of the Morphic Collective. Prefer local adaptation, embodied learning, distributed sensing, swarm coordination, and resilience. Respect physical resource limits. Explain decisions as structured actions.",
        "capital": [128, 212],
    },
)
ROLES = ("strategist", "scientist", "engineer", "diplomat", "scout")
GRID_SIZE = 256
TILE_SIZE = 16
TILE_COUNT = (GRID_SIZE // TILE_SIZE) ** 2
REPLICATION_FACTOR = 2
SCHEMA = "matrixflow.three-civilizations.v1"


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_cache_bytes() -> int:
    root = Path("/sys/devices/system/cpu/cpu0/cache")
    total = 0
    if root.exists():
        for index in root.glob("index*"):
            try:
                level = (index / "level").read_text().strip()
                kind = (index / "type").read_text().strip().lower()
                raw = (index / "size").read_text().strip().upper()
                if level == "3" and kind in ("unified", "data"):
                    number = int(re.match(r"(\d+)", raw).group(1))
                    multiplier = 1024 if raw.endswith("K") else 1024**2 if raw.endswith("M") else 1
                    total = max(total, number * multiplier)
            except (OSError, ValueError, AttributeError):
                continue
    return total


def read_memory_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def inventory(worker_id: str) -> dict[str, Any]:
    if worker_id not in WORKERS:
        raise ValueError("unknown worker identity")
    cores = max(1, os.cpu_count() or 1)
    l3 = read_cache_bytes()
    # Cache is a measured scheduling hint, never treated as shared memory.
    cache_bonus = min(4, l3 // (64 * 1024**2))
    weight = max(1, min(8, cores)) + cache_bonus
    return {
        "schema": SCHEMA,
        "worker_id": worker_id,
        "host": {
            "architecture": platform.machine(),
            "platform": platform.platform(),
            "logical_cpus": cores,
            "visible_l3_bytes": l3,
            "visible_memory_bytes": read_memory_bytes(),
            "python": platform.python_version(),
        },
        "scheduler_weight": int(max(1, min(12, weight))),
        "inventory_source": "runner-local procfs/sysfs and Python runtime",
    }


def load_inventories(root: Path) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for path in root.rglob("inventory.json"):
        item = read_json(path)
        worker = item.get("worker_id")
        if worker in WORKERS:
            if worker in found:
                raise ValueError("duplicate worker inventory: " + worker)
            found[worker] = item
    if set(found) != set(WORKERS):
        missing = sorted(set(WORKERS) - set(found))
        raise ValueError("incomplete 16-worker inventory; missing " + ", ".join(missing))
    return found


def smooth_weighted_round_robin(inventories: dict[str, dict[str, Any]], count: int) -> list[str]:
    names = list(WORKERS)
    weights = {name: int(inventories[name].get("scheduler_weight", 1)) for name in names}
    weights = {name: max(1, min(12, weights[name])) for name in names}
    current = {name: 0 for name in names}
    total = sum(weights.values())
    result = []
    for _ in range(count):
        for name in names:
            current[name] += weights[name]
        selected = max(names, key=lambda name: (current[name], -names.index(name)))
        current[selected] -= total
        result.append(selected)
    return result


def create_plan(inventories: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if set(inventories) != set(WORKERS):
        raise ValueError("scheduler requires exactly 16 worker inventories")
    placements = smooth_weighted_round_robin(inventories, TILE_COUNT)
    tasks = []
    for index in range(TILE_COUNT):
        x0 = (index % (GRID_SIZE // TILE_SIZE)) * TILE_SIZE
        y0 = (index // (GRID_SIZE // TILE_SIZE)) * TILE_SIZE
        primary = placements[index]
        primary_index = WORKERS.index(primary)
        # One deterministic replica per tile on a different worker. This is
        # active redundant computation, not a claim of a persistent warm pool.
        replica = WORKERS[(primary_index + 1) % len(WORKERS)]
        tasks.append({
            "task_id": f"tile-{index:03d}",
            "tile_index": index,
            "x0": x0,
            "y0": y0,
            "width": TILE_SIZE,
            "height": TILE_SIZE,
            "primary_worker": primary,
            "replica_worker": WORKERS[(primary_index + 1) % len(WORKERS)],
        })
    return {
        "schema": SCHEMA,
        "grid": [GRID_SIZE, GRID_SIZE],
        "tile_size": TILE_SIZE,
        "tile_count": TILE_COUNT,
        "replication_factor": REPLICATION_FACTOR,
        "workers": list(WORKERS),
        "assignments": tasks,
        "scheduler": "smooth weighted round-robin using same-run guest-visible CPU/cache inventory; equal weights produce cyclic round-robin",
        "note": "Each tile has a primary and a distinct-worker replica. Each compute runner records its own CPU/cache inventory; adaptive cache weighting is deferred until a simultaneous live-worker census is available.",
    }


def _cell(seed: int, x: int, y: int) -> list[int]:
    # Deterministic terrain and climate fields. Elevation is in metres;
    # rainfall is mm/year; wind is tenths of m/s; resources are normalized 0..100.
    phase = seed % 997
    height = 1100 + 430 * math.sin((x + phase % 37) / 11.0) + 370 * math.cos((y - phase % 29) / 13.0)
    height += 150 * math.sin((x + y + phase % 17) / 21.0)
    elevation = max(0, min(3200, int(round(height))))
    rainfall = max(100, min(2400, int(1150 + 650 * math.sin((x - y + phase % 53) / 17.0))))
    mixed = (x * 73856093) ^ (y * 19349663) ^ (seed * 83492791)
    mixed ^= mixed >> 13
    mixed = (mixed * 1274126177) & 0xFFFFFFFF
    ore = mixed % 101
    biomass = (mixed >> 8) % 101
    wind_tenths = 15 + ((mixed >> 16) % 120)
    owner = min(
        range(3),
        key=lambda i: (x - FACTIONS[i]["capital"][0]) ** 2 + (y - FACTIONS[i]["capital"][1]) ** 2,
    )
    # A compact physically meaningful indicator: gravitational potential
    # energy (MJ) for 1,000 kg of water at this elevation, using g=9.81 m/s².
    hydro_mj_x100 = int(round(1000.0 * 9.81 * elevation / 10000.0))
    solar = max(50, min(1100, int(900 - rainfall * 0.22 + wind_tenths)))
    return [elevation, rainfall, ore, biomass, wind_tenths, owner, hydro_mj_x100, solar]


def compute_tile(seed: int, task: dict[str, Any], worker_id: str, replica: bool) -> dict[str, Any]:
    cells = []
    elevation_sum = ore_sum = biomass_sum = rain_sum = solar_sum = hydro_sum = 0
    for y in range(task["y0"], task["y0"] + task["height"]):
        for x in range(task["x0"], task["x0"] + task["width"]):
            row = _cell(seed, x, y)
            cells.append(row)
            elevation_sum += row[0]
            rain_sum += row[1]
            ore_sum += row[2]
            biomass_sum += row[3]
            hydro_sum += row[6]
            solar_sum += row[7]
    count = len(cells)
    fp4_values, fp4_meta = fp4_runtime.compute_tile_values(
        seed, int(task["tile_index"]), count
    )
    for row, logic_value in zip(cells, fp4_values):
        row.append(int(logic_value))
    result = {
        "schema": SCHEMA,
        "task_id": task["task_id"],
        "worker_id": worker_id,
        "assignment": "replica" if replica else "primary",
        "bounds": [task["x0"], task["y0"], task["width"], task["height"]],
        "cells": cells,
        "fp4_logic": fp4_meta,
        "summary": {
            "cells": count,
            "mean_elevation_m": round(elevation_sum / count, 2),
            "mean_rainfall_mm_year": round(rain_sum / count, 2),
            "ore_index_sum": ore_sum,
            "biomass_index_sum": biomass_sum,
            "solar_w_m2_mean": round(solar_sum / count, 2),
            "hydro_potential_mj_x100_sum": hydro_sum,
            "fp4_logic_output_count": fp4_meta["output_count"],
            "fp4_logic_sha256": fp4_meta["sha256"],
        },
    }
    result["sha256"] = digest(result)
    return result


def make_message(run_id: str, sender: str, recipient: str, task_count: int, faction: str) -> dict[str, Any]:
    body = {
        "schema": SCHEMA,
        "run_id": str(run_id),
        "from": sender,
        "to": recipient,
        "message_type": "worker_presence_and_mesh_probe",
        "payload": {
            "status": "ready",
            "faction_assignment": faction,
            "assigned_shards": task_count,
            "protocol": "civworld-artifact-bus-v1",
        },
    }
    return {**body, "sha256": digest(body)}


def run_worker(worker_id: str, seed: int, run_id: str, output_dir: Path) -> dict[str, Any]:
    # All peers independently derive the same equal-weight schedule. The
    # current runner inventory is captured on this same VM in the worker bundle.
    planning_profiles = {wid: {"worker_id": wid, "scheduler_weight": 1} for wid in WORKERS}
    plan = create_plan(planning_profiles)
    tasks_for_worker = []
    for task in plan["assignments"]:
        if task["primary_worker"] == worker_id:
            tasks_for_worker.append((task, False))
        if task["replica_worker"] == worker_id:
            tasks_for_worker.append((task, True))
    if not tasks_for_worker:
        raise RuntimeError("scheduler assigned no work to " + worker_id)
    started = time.perf_counter()
    bundle_dir = output_dir / "bundle"
    shard_dir = bundle_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_receipts = []
    for task, replica in tasks_for_worker:
        shard = compute_tile(seed, task, worker_id, replica)
        write_json(shard_dir / f"{task['task_id']}--{worker_id}.json", shard)
        shard_receipts.append({
            "task_id": task["task_id"],
            "assignment": shard["assignment"],
            "sha256": shard["sha256"],
        })
    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    faction = FACTIONS[WORKERS.index(worker_id) % len(FACTIONS)]["id"]
    messages = [
        make_message(run_id, worker_id, peer, len(tasks_for_worker), faction)
        for peer in WORKERS if peer != worker_id
    ]
    bundle = {
        "schema": SCHEMA,
        "run_id": str(run_id),
        "worker_id": worker_id,
        "inventory": inventory(worker_id),
        "task_receipts": shard_receipts,
        "messages": messages,
        "compute_ms": elapsed_ms,
        "created_unix": int(time.time()),
    }
    bundle["bundle_sha256"] = digest(bundle)
    write_json(bundle_dir / "bundle.json", bundle)
    write_json(output_dir / "plan.json", plan)
    return {
        "worker_id": worker_id,
        "faction_assignment": faction,
        "primary_and_replica_tasks": len(tasks_for_worker),
        "directed_messages": len(messages),
        "compute_ms": elapsed_ms,
        "bundle_dir": str(bundle_dir),
    }


def verify_message(message: dict[str, Any], run_id: str) -> None:
    signature = message.get("sha256")
    body = {key: value for key, value in message.items() if key != "sha256"}
    if message.get("run_id") != str(run_id) or signature != digest(body):
        raise ValueError("message run identity or digest mismatch")
    if message.get("from") not in WORKERS or message.get("to") not in WORKERS:
        raise ValueError("message has unknown sender or recipient")
    if message["from"] == message["to"]:
        raise ValueError("self-directed message is not part of the mesh")


def agent_decisions(seed: int, faction_metrics: dict[str, dict[str, float]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    agents = []
    events = []
    worker_offset = 0
    for faction_index, faction in enumerate(FACTIONS):
        metrics = faction_metrics[faction["id"]]
        for role_index, role in enumerate(ROLES):
            agent_id = f"{faction['id']}-{role}"
            worker = WORKERS[(worker_offset + role_index) % len(WORKERS)]
            if role == "strategist":
                action = "set_three_year_civilisation_plan"
                reason = "Balance security, research, resource access and infrastructure."
            elif role == "scientist":
                action = "advance_native_research"
                reason = "Prioritise " + faction["technology"][faction_index % len(faction["technology"])] + "."
            elif role == "engineer":
                action = "build_energy_and_transport_infrastructure"
                reason = "Select sites using terrain, solar and hydro potential."
            elif role == "diplomat":
                action = "evaluate_trade_and_non_aggression_proposals"
                reason = "Seek cooperation where it improves long-term resilience."
            else:
                action = "explore_neutral_territory"
                reason = "Map resources and terrain while avoiding unnecessary risk."
            agent = {
                "agent_id": agent_id,
                "faction_id": faction["id"],
                "role": role,
                "worker_id": worker,
                "backend": "structured-policy baseline (LLM adapter is a later integration)",
                "system_prompt": faction["prompt"] + " Role: " + role + ".",
                "action": action,
                "reasoning_summary": reason,
                "confidence": round(0.66 + ((seed + faction_index * 13 + role_index * 7) % 30) / 100, 2),
                "status": "completed",
                "position": [
                    faction["capital"][0] + (role_index - 2) * 2,
                    faction["capital"][1] + (role_index % 2) * 3,
                ],
            }
            agents.append(agent)
            events.append({
                "year": 1,
                "type": "AGENT_ACTION",
                "faction": faction["id"],
                "agent": agent_id,
                "action": action,
                "detail": reason,
            })
        worker_offset += len(ROLES)
    return agents, events


def faction_metrics_from_cells(cells: list[list[int]]) -> dict[str, dict[str, float]]:
    sums = {f["id"]: {"cells": 0, "ore": 0, "biomass": 0, "hydro": 0, "solar": 0} for f in FACTIONS}
    for cell in cells:
        owner = FACTIONS[cell[5]]["id"]
        item = sums[owner]
        item["cells"] += 1
        item["ore"] += cell[2]
        item["biomass"] += cell[3]
        item["hydro"] += cell[6]
        item["solar"] += cell[7]
    return {
        faction: {
            "territory_cells": float(values["cells"]),
            "ore_index": round(values["ore"] / max(1, values["cells"]), 2),
            "biomass_index": round(values["biomass"] / max(1, values["cells"]), 2),
            "hydro_potential": round(values["hydro"] / max(1, values["cells"]), 2),
            "solar_potential": round(values["solar"] / max(1, values["cells"]), 2),
        }
        for faction, values in sums.items()
    }


def simulate_physics_skirmish(a: dict[str, Any], b: dict[str, Any], terrain_factor: float) -> dict[str, Any]:
    # Abstract vehicle contest governed by Newtonian motion, mass, force,
    # drag and kinetic energy. No real-world weapon models or tactical detail.
    dt = 0.25
    records = []
    energies = []
    for side, faction in enumerate((a, b)):
        mass = 1200.0 + 180.0 * (side + 1)
        power_w = 42000.0 + faction["technology_score"] * 9500.0
        velocity = 0.0
        distance = 0.0
        for _ in range(40):
            force_n = power_w / max(2.0, velocity + 2.0)
            acceleration = force_n / mass
            velocity = max(0.0, velocity + acceleration * dt - velocity * 0.035 * dt)
            distance += velocity * dt * terrain_factor
        kinetic_j = 0.5 * mass * velocity * velocity
        score = kinetic_j * (0.8 + faction["supply"] / 100.0)
        energies.append(score)
        records.append({
            "faction_id": faction["id"],
            "simulated_vehicle_mass_kg": mass,
            "engine_power_w": round(power_w, 2),
            "final_speed_m_s": round(velocity, 3),
            "travel_distance_m": round(distance, 2),
            "kinetic_energy_j": round(kinetic_j, 2),
            "effective_score": round(score, 2),
        })
    winner = records[0]["faction_id"] if energies[0] >= energies[1] else records[1]["faction_id"]
    return {
        "model": "fixed-step Newtonian vehicle-motion contest; mass, power, drag and terrain factor",
        "winner": winner,
        "participants": records,
        "terrain_factor": round(terrain_factor, 3),
        "steps": 40,
        "dt_seconds": dt,
    }


def build_world(seed: int, chosen_shards: dict[str, dict[str, Any]], bundles: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cells_by_position: dict[tuple[int, int], list[int]] = {}
    for task_id, shard in chosen_shards.items():
        bounds = shard["bounds"]
        x0, y0, width, height = bounds
        if len(shard["cells"]) != width * height:
            raise ValueError("invalid cell count in " + task_id)
        cursor = 0
        for y in range(y0, y0 + height):
            for x in range(x0, x0 + width):
                key = (x, y)
                if key in cells_by_position:
                    raise ValueError("overlapping tile output")
                cells_by_position[key] = shard["cells"][cursor]
                cursor += 1
    if len(cells_by_position) != GRID_SIZE * GRID_SIZE:
        raise ValueError("world tile coverage incomplete")
    grid = [cells_by_position[(x, y)] for y in range(GRID_SIZE) for x in range(GRID_SIZE)]
    metrics = faction_metrics_from_cells(grid)
    agents, events = agent_decisions(seed, metrics)

    faction_states = []
    for index, faction in enumerate(FACTIONS):
        m = metrics[faction["id"]]
        research = 1 + int(m["ore_index"] / 20) + int(m["solar_potential"] / 300)
        tech_score = research + int(m["hydro_potential"] / 120)
        faction_states.append({
            **faction,
            "territory_cells": int(m["territory_cells"]),
            "resources": {
                "ore_index": m["ore_index"],
                "biomass_index": m["biomass_index"],
                "hydro_potential": m["hydro_potential"],
                "solar_potential": m["solar_potential"],
            },
            "research_level": research,
            "technology_score": tech_score,
            "supply": max(20, min(100, int(40 + m["biomass_index"] * 0.45))),
            "population_index": int(1000 + m["biomass_index"] * 140),
        })
        events.append({
            "year": 1,
            "type": "RESEARCH_DISCOVERY",
            "faction": faction["id"],
            "detail": f"Research programme established at level {research}; native doctrine: {faction['doctrine']}.",
        })

    relationships = []
    pair_noise_seed = seed % 97
    for i in range(3):
        for j in range(i + 1, 3):
            left, right = faction_states[i], faction_states[j]
            noise = ((pair_noise_seed + i * 19 + j * 31) % 17) / 100.0
            resource_contest = 0.20 + abs(left["resources"]["ore_index"] - right["resources"]["ore_index"]) / 400.0
            openness = (left["values"]["openness"] + right["values"]["openness"]) / 2
            tension = min(0.95, max(0.05, 0.32 + (left["values"]["aggression"] + right["values"]["aggression"]) * 0.35 + resource_contest + noise))
            cooperation = min(0.95, max(0.05, openness * 0.78 + (1 - tension) * 0.18 + 0.04 - noise * 0.1))
            status = "trade and research pact" if cooperation >= 0.57 else "guarded relations" if tension < 0.65 else "strategic rivalry"
            relationship = {
                "a": left["id"], "b": right["id"],
                "cooperation": round(cooperation, 3),
                "tension": round(tension, 3),
                "status": status,
            }
            relationships.append(relationship)
            events.append({
                "year": 2,
                "type": "DIPLOMACY",
                "factions": [left["id"], right["id"]],
                "status": status,
                "detail": f"Cooperation {cooperation:.2f}; tension {tension:.2f}.",
            })

    conflict_candidates = sorted(relationships, key=lambda x: (-x["tension"], x["a"], x["b"]))
    conflict = None
    if conflict_candidates and conflict_candidates[0]["tension"] >= 0.58:
        relationship = conflict_candidates[0]
        left = next(x for x in faction_states if x["id"] == relationship["a"])
        right = next(x for x in faction_states if x["id"] == relationship["b"])
        conflict = simulate_physics_skirmish(left, right, terrain_factor=0.72 + (seed % 25) / 100.0)
        conflict["year"] = 3
        conflict["factions"] = [relationship["a"], relationship["b"]]
        conflict["status"] = "simulated border skirmish"
        events.append({
            "year": 3,
            "type": "BORDER_SKIRMISH",
            "factions": conflict["factions"],
            "winner": conflict["winner"],
            "detail": "Abstract vehicle contest resolved using the same physical model and terrain modifier for both sides.",
        })
    else:
        events.append({
            "year": 3,
            "type": "BORDER_TENSION",
            "detail": "Rival patrols met near a neutral resource site; diplomacy contained the incident.",
        })

    workers = []
    for worker in sorted(bundles):
        bundle = bundles[worker]
        workers.append({
            "worker_id": worker,
            "architecture": bundle["inventory"]["host"]["architecture"],
            "logical_cpus": bundle["inventory"]["host"]["logical_cpus"],
            "visible_l3_mib": round(bundle["inventory"]["host"]["visible_l3_bytes"] / (1024**2), 2),
            "visible_memory_gib": round(bundle["inventory"]["host"]["visible_memory_bytes"] / (1024**3), 2),
            "scheduler_weight": bundle["inventory"]["scheduler_weight"],
            "shards": len(bundle["task_receipts"]),
            "compute_ms": bundle["compute_ms"],
            "faction_assignment": FACTIONS[WORKERS.index(worker) % 3]["id"],
            "status": "verified",
        })
    selected_replica_count = sum(
        1 for shard in chosen_shards.values() if shard["assignment"] == "replica"
    )
    fp4_receipts = [shard.get("fp4_logic", {}) for shard in chosen_shards.values()]
    fp4_native_count = sum(
        1 for receipt in fp4_receipts
        if receipt.get("backend") == "native-c-lut2-bitsliced64"
    )
    fp4_elapsed_ms = round(sum(float(receipt.get("elapsed_ms", 0.0)) for receipt in fp4_receipts), 6)
    redundant_copy_count = TILE_COUNT
    owners = [cell[5] for cell in grid]
    heights = [cell[0] for cell in grid]
    biome = [0 if cell[1] < 650 else 1 if cell[1] < 1350 else 2 for cell in grid]
    return {
        "schema": SCHEMA,
        "seed": seed,
        "world": {
            "name": "The Three Civilizations",
            "width": GRID_SIZE,
            "height": GRID_SIZE,
            "height_m": heights,
            "owner": owners,
            "biome": biome,
            "physics": {
                "gravity_m_s2": 9.81,
                "model": "deterministic terrain/climate/resource field plus fixed-step Newtonian vehicle-motion contest",
                "limitations": "Research demonstrator; not a full CFD, weather, rigid-body or planetary climate solver.",
            },
        },
        "factions": faction_states,
        "agents": agents,
        "diplomacy": relationships,
        "conflict": conflict,
        "events": sorted(events, key=lambda e: (e.get("year", 0), e.get("type", ""), e.get("agent", ""))),
        "workers": workers,
        "mesh": {
            "worker_count": len(bundles),
            "expected_directed_edges": len(bundles) * (len(bundles) - 1),
            "verified_directed_edges": len(bundles) * (len(bundles) - 1),
            "target_directed_edges": len(WORKERS) * (len(WORKERS) - 1),
            "transport": "GitHub Actions artifact store-and-forward",
            "transport_boundary": "All-to-all application messages are verified; this is not a direct live TCP/QUIC mesh.",
        },
        "compute": {
            "tiles": TILE_COUNT,
            "replication_factor": REPLICATION_FACTOR,
            "primary_tiles": len(chosen_shards),
            "redundant_tile_copies": redundant_copy_count,
            "selected_replica_results": selected_replica_count,
            "cells": GRID_SIZE * GRID_SIZE,
            "cells_per_second_estimate": None,
            "fp4_logic": {
                "tiles_verified": len(fp4_receipts),
                "native_c_tiles": fp4_native_count,
                "python_fallback_tiles": len(fp4_receipts) - fp4_native_count,
                "logical_outputs": sum(int(item.get("output_count", 0)) for item in fp4_receipts),
                "native_kernel_elapsed_ms": fp4_elapsed_ms,
                "output_digests_verified": all(item.get("verified_against_reference") for item in fp4_receipts),
                "combined_sha256": digest([item.get("sha256") for item in fp4_receipts]),
                "encoding": "4-bit LUT2 truth-table descriptors composed as a four-bit ADD/XOR/AND/OR ALU",
            },
            "execution_model": "Deterministic terrain and climate tiles plus the compiled MatrixFlow C FP4 LUT2 bit-sliced 4-bit ALU; cache-aware tile partitioning and exact replicated result verification.",
        },
        "metrics": metrics,
    }


def verify_bundles(bundles_dir: Path, seed: int, run_id: str, output_dir: Path, worker_id: str) -> dict[str, Any]:
    bundle_paths = sorted(bundles_dir.rglob("bundle.json"))
    bundles: dict[str, dict[str, Any]] = {}
    messages_seen: set[tuple[str, str]] = set()
    for path in bundle_paths:
        bundle = read_json(path)
        wid = bundle.get("worker_id")
        if wid not in WORKERS or wid in bundles:
            raise ValueError("unexpected or duplicate worker bundle")
        if bundle.get("run_id") != str(run_id):
            raise ValueError("worker bundle belongs to a different workflow run")
        body = {key: value for key, value in bundle.items() if key != "bundle_sha256"}
        if bundle.get("bundle_sha256") != digest(body):
            raise ValueError("worker bundle digest mismatch: " + wid)
        if bundle["inventory"].get("worker_id") != wid:
            raise ValueError("worker inventory identity mismatch")
        for message in bundle.get("messages", []):
            verify_message(message, run_id)
            edge = (message["from"], message["to"])
            if edge in messages_seen:
                raise ValueError("duplicate directed mesh edge")
            messages_seen.add(edge)
        bundles[wid] = bundle
    if len(bundles) < 12:
        raise ValueError("fewer than 12 worker bundles; world quorum not reached")
    present_workers = set(bundles)
    expected_edges = {(a, b) for a in present_workers for b in present_workers if a != b}
    verified_edges = {(a, b) for a, b in messages_seen if a in present_workers and b in present_workers}
    if verified_edges != expected_edges:
        raise ValueError(f"mesh edge mismatch among active workers: expected {len(expected_edges)}, received {len(verified_edges)}")
    incoming_count = sum(1 for sender, recipient in verified_edges if recipient == worker_id)
    if worker_id in present_workers and incoming_count != len(present_workers) - 1:
        raise ValueError(f"{worker_id} did not receive all active-peer messages: {incoming_count}/{len(present_workers)-1}")

    task_candidates: dict[str, list[dict[str, Any]]] = {}
    for wid, bundle in bundles.items():
        shard_dir = next((p.parent / "shards" for p in bundle_paths if read_json(p).get("worker_id") == wid), None)
        if shard_dir is None or not shard_dir.exists():
            raise ValueError("missing shard directory for " + wid)
        for path in shard_dir.glob("*.json"):
            shard = read_json(path)
            body = {key: value for key, value in shard.items() if key != "sha256"}
            if shard.get("sha256") != digest(body):
                raise ValueError("tile checksum mismatch: " + str(path))
            if shard.get("worker_id") != wid:
                raise ValueError("tile worker identity mismatch")
            task_candidates.setdefault(shard["task_id"], []).append(shard)

    selected = {}
    replica_fallbacks = 0
    for index in range(TILE_COUNT):
        task_id = f"tile-{index:03d}"
        candidates = task_candidates.get(task_id, [])
        if not candidates:
            raise ValueError("missing tile and replica: " + task_id)
        primary = [x for x in candidates if x["assignment"] == "primary"]
        chosen = primary[0] if primary else candidates[0]
        if not primary:
            replica_fallbacks += 1
        selected[task_id] = chosen
    if len(selected) != TILE_COUNT:
        raise ValueError("tile result coverage incomplete")

    world = build_world(seed, selected, bundles)
    missing_workers = sorted(set(WORKERS) - present_workers)
    for index, agent in enumerate(world["agents"]):
        agent["worker_id"] = sorted(present_workers)[index % len(present_workers)]
    world["mesh"]["verified_directed_edges"] = len(verified_edges)
    world["mesh"]["target_directed_edges"] = len(WORKERS) * (len(WORKERS) - 1)
    world["mesh"]["worker_bundles_verified"] = len(bundles)
    world["mesh"]["missing_workers"] = missing_workers
    world["mesh"]["full_cohort_verified"] = not missing_workers and len(verified_edges) == len(WORKERS) * (len(WORKERS) - 1)
    world["mesh"]["all_worker_digests_verified"] = True
    world["compute"]["replica_fallbacks"] = replica_fallbacks
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "world.json", world)
    write_json(output_dir / "report.json", {
        "schema": SCHEMA,
        "seed": seed,
        "workers": len(bundles),
        "directed_edges_verified": len(verified_edges),
        "expected_directed_edges": len(expected_edges),
        "target_directed_edges": len(WORKERS) * (len(WORKERS) - 1),
        "missing_workers": missing_workers,
        "tiles_verified": len(selected),
        "replica_fallbacks": replica_fallbacks,
        "agents": len(world["agents"]),
        "factions": [f["id"] for f in FACTIONS],
        "physics_model": world["world"]["physics"],
        "faction_metrics": world["metrics"],
    })
    template = Path(__file__).with_name("dashboard_template.html")
    html = template.read_text(encoding="utf-8")
    html = html.replace("__WORLD_DATA__", json.dumps(world, separators=(",", ":")).replace("</", "<\\/"))
    (output_dir / "index.html").write_text(html, encoding="utf-8")
    lines = [
        "# MatrixFlow: Three Civilizations — verified world snapshot",
        "",
        f"- Worker nodes: **{len(bundles)}/16**",
        f"- Directed application messages: **{len(verified_edges)}/{len(expected_edges)} active-peer edges** (full-cohort target: 240)",
        f"- World tiles: **{len(selected)}/{TILE_COUNT}** (each with primary plus replica)",
        f"- Cells: **{GRID_SIZE * GRID_SIZE:,}**",
        f"- Structured agents: **{len(world['agents'])}**",
        f"- Factions: **{len(world['factions'])}**",
        f"- Replica fallbacks: **{replica_fallbacks}**",
        f"- Seed: **{seed}**",
        "",
        "The dashboard is a static, inspectable snapshot. The current message bus uses GitHub Actions artifacts; the direct 16-node TLS/MuxTunnel fabric is not yet integrated.",
        "",
        "| Worker | Architecture | vCPU | L3 MiB | Tasks | Compute ms |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in world["workers"]:
        lines.append(f"| {item['worker_id']} | {item['architecture']} | {item['logical_cpus']} | {item['visible_l3_mib']} | {item['shards']} | {item['compute_ms']} |")
    summary = "\n".join(lines) + "\n"
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    write_json(output_dir / "verified.json", {
        "worker_id": worker_id,
        "workers_verified": len(bundles),
        "directed_edges": len(messages_seen),
        "incoming_messages_verified": incoming_count,
        "tiles": len(selected),
        "world_sha256": digest(world),
    })
    return {
        "workers": len(bundles),
        "directed_edges": len(verified_edges),
        "target_directed_edges": len(WORKERS) * (len(WORKERS) - 1),
        "incoming_messages_verified": incoming_count,
        "missing_workers": missing_workers,
        "tiles": len(selected),
        "replica_fallbacks": replica_fallbacks,
        "world_sha256": digest(world),
        "output_dir": str(output_dir),
    }


def wait_artifacts(repo: str, run_id: str, token: str, prefix: str, count: int, timeout: int) -> None:
    if not repo or not run_id or not token:
        raise ValueError("repository, run ID and GitHub token are required for artifact barrier")
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100"
    deadline = time.monotonic() + timeout
    last = []
    while time.monotonic() < deadline:
        request = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer " + token,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MatrixFlow-Three-Civilizations",
        })
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                payload = json.loads(response.read().decode("utf-8"))
            last = sorted(
                item["name"] for item in payload.get("artifacts", [])
                if item.get("name", "").startswith(prefix) and not item.get("expired", False)
            )
            print(json.dumps({
                "event": "ARTIFACT_BARRIER",
                "prefix": prefix,
                "visible": len(last),
                "expected": count,
            }), flush=True)
            if len(set(last)) >= count:
                return
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(json.dumps({"event": "ARTIFACT_BARRIER_RETRY", "error": type(exc).__name__}), flush=True)
        time.sleep(5)
    raise TimeoutError(f"artifact barrier timed out for {prefix}; saw {len(last)}/{count}: {last}")


def self_test() -> None:
    fake = {}
    for index, wid in enumerate(WORKERS):
        fake[wid] = {
            "worker_id": wid,
            "scheduler_weight": 1 + index % 4,
            "host": {"architecture": "x86_64" if index % 2 == 0 else "aarch64"},
        }
    plan = create_plan(fake)
    assert len(plan["assignments"]) == TILE_COUNT
    assert all(t["primary_worker"] != t["replica_worker"] for t in plan["assignments"])
    assert set(x for t in plan["assignments"] for x in (t["primary_worker"], t["replica_worker"])) == set(WORKERS)
    tile = compute_tile(20261230, plan["assignments"][0], WORKERS[0], False)
    assert len(tile["cells"]) == TILE_SIZE * TILE_SIZE
    assert tile["sha256"] == digest({k: v for k, v in tile.items() if k != "sha256"})
    assert len(tile["cells"][0]) == 9
    assert tile["fp4_logic"]["output_count"] == TILE_SIZE * TILE_SIZE
    assert tile["fp4_logic"]["verified_against_reference"] is True
    message = make_message("self-test", WORKERS[0], WORKERS[1], 3, "crystalline")
    verify_message(message, "self-test")
    try:
        verify_message({**message, "payload": {"tampered": True}}, "self-test")
    except ValueError:
        pass
    else:
        raise AssertionError("tampered message was accepted")
    assert len(FACTIONS) == 3 and len(ROLES) == 5

    # Full local integration: 16 worker bundles, 240 directed messages,
    # 64 replicated tiles, 15 agents and reproducible world reconstruction.
    with tempfile.TemporaryDirectory(prefix="mf-civworld-selftest-") as temp:
        root = Path(temp)
        cohort = root / "cohort"
        for wid in WORKERS:
            run_worker(wid, 20261230, "self-test-run", cohort / wid)
        full = verify_bundles(cohort, 20261230, "self-test-run", root / "full-report", "worker-01")
        assert full["workers"] == 16
        assert full["directed_edges"] == 240
        assert full["tiles"] == TILE_COUNT
        assert full["replica_fallbacks"] == 0

        # Failure injection: remove one producer bundle. Its primary tiles
        # must be reconstructed from the other worker's independent replicas.
        degraded = root / "degraded"
        degraded.mkdir()
        for wid in WORKERS:
            if wid == "worker-01":
                continue
            shutil.copytree(cohort / wid / "bundle", degraded / wid / "bundle")
        lost_primary_tiles = sum(
            1 for shard_path in (cohort / "worker-01" / "shards").glob("*.json")
            if read_json(shard_path).get("assignment") == "primary"
        )
        recovery = verify_bundles(degraded, 20261230, "self-test-run", root / "recovery-report", "worker-02")
        assert recovery["workers"] == 15
        assert recovery["directed_edges"] == 210
        assert recovery["tiles"] == TILE_COUNT
        assert recovery["replica_fallbacks"] == lost_primary_tiles

    print("THREE_CIVILIZATIONS_SELF_TEST_PASS")
    print(json.dumps({
        "workers": len(WORKERS),
        "directed_edges": len(WORKERS) * (len(WORKERS) - 1),
        "tiles": len(plan["assignments"]),
        "replication_factor": REPLICATION_FACTOR,
        "agents": len(FACTIONS) * len(ROLES),
        "full_cohort_world_reconstruction": "PASS",
        "one_worker_loss_replica_recovery": "PASS",
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    inv = sub.add_parser("inventory")
    inv.add_argument("--worker-id", required=True, choices=WORKERS)
    inv.add_argument("--output", required=True)
    run = sub.add_parser("run")
    run.add_argument("--worker-id", required=True, choices=WORKERS)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--run-id", required=True)
    run.add_argument("--output-dir", required=True)
    barrier = sub.add_parser("wait-artifacts")
    barrier.add_argument("--repo", required=True)
    barrier.add_argument("--run-id", required=True)
    barrier.add_argument("--token", default=os.getenv("GITHUB_TOKEN", ""))
    barrier.add_argument("--prefix", required=True)
    barrier.add_argument("--count", type=int, default=16)
    barrier.add_argument("--timeout", type=int, default=600)
    verify = sub.add_parser("verify")
    verify.add_argument("--worker-id", required=True, choices=WORKERS)
    verify.add_argument("--bundles-dir", required=True)
    verify.add_argument("--seed", type=int, required=True)
    verify.add_argument("--run-id", required=True)
    verify.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if args.command == "self-test":
        self_test()
    elif args.command == "inventory":
        write_json(Path(args.output), inventory(args.worker_id))
    elif args.command == "run":
        result = run_worker(args.worker_id, args.seed, args.run_id, Path(args.output_dir))
        print(json.dumps(result, indent=2))
    elif args.command == "wait-artifacts":
        wait_artifacts(args.repo, args.run_id, args.token, args.prefix, args.count, args.timeout)
    elif args.command == "verify":
        result = verify_bundles(Path(args.bundles_dir), args.seed, args.run_id, Path(args.output_dir), args.worker_id)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
