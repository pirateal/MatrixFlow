#!/usr/bin/env python3
"""Deterministic multi-year society evolution for MatrixFlow Three Civilizations.

The engine can consult an optional OpenAI-compatible MatrixFlow model endpoint
for bounded policy weights. Without an endpoint it uses reproducible,
faction-specific structured policies. Model output is never executable code:
it can only adjust four numeric budget weights.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import urllib.request
from typing import Any

DOCTRINE_BONUS = {
    "crystalline": {"research": 1.12, "infrastructure": 1.06, "resilience": 0.96},
    "silicon": {"research": 1.16, "infrastructure": 1.10, "resilience": 0.92},
    "morphic": {"research": 1.02, "infrastructure": 0.98, "resilience": 1.16},
}
DEFAULT_POLICY = {
    "crystalline": {"research": 0.38, "infrastructure": 0.32, "diplomacy": 0.18, "resilience": 0.12},
    "silicon": {"research": 0.42, "infrastructure": 0.30, "diplomacy": 0.16, "resilience": 0.12},
    "morphic": {"research": 0.29, "infrastructure": 0.19, "diplomacy": 0.22, "resilience": 0.30},
}
DISCOVERIES = {
    "crystalline": [
        "FP4 adaptive circuit compiler",
        "cache-local lattice routing",
        "reversible tile coordination fabric",
        "self-checking crystalline infrastructure",
        "multidimensional energy optimisation",
    ],
    "silicon": [
        "context-efficient society model",
        "heterogeneous memory fabric",
        "collaborative planning mesh",
        "adaptive compiler ecosystem",
        "distributed inference operating system",
    ],
    "morphic": [
        "event-driven sensor ecology",
        "adaptive swarm logistics",
        "self-organising repair network",
        "collective environmental memory",
        "resilient embodied coordination",
    ],
}
ROLE_ACTIONS = {
    "strategist": ("allocate_society_budget", "Balance research, infrastructure, diplomacy and resilience."),
    "scientist": ("run_native_technology_experiment", "Test a doctrine-specific research hypothesis."),
    "engineer": ("upgrade_physical_infrastructure", "Use local resources to improve durable infrastructure."),
    "diplomat": ("negotiate_inter_civilisation_agreement", "Seek exchanges that improve long-term security and prosperity."),
    "scout": ("survey_frontier_and_resources", "Map terrain, resources and opportunities beyond the capital."),
}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _noise(seed: int, year: int, index: int) -> float:
    value = (int(seed) * 0x45D9F3B + year * 0x119DE1F3 + index * 0x3449) & 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x45D9F3B) & 0xFFFFFFFF
    value ^= value >> 16
    return ((value % 2001) / 1000.0) - 1.0


def _normalise_policy(raw: dict[str, Any]) -> dict[str, float]:
    keys = ("research", "infrastructure", "diplomacy", "resilience")
    values = {key: _clamp(raw.get(key, 0.0), 0.0, 1.0) for key in keys}
    total = sum(values.values())
    if total <= 0.0001:
        raise ValueError("policy weights must have a positive sum")
    return {key: round(value / total, 5) for key, value in values.items()}


def _model_policy(faction: dict[str, Any], year: int, context: dict[str, Any]) -> tuple[dict[str, float] | None, dict[str, Any]]:
    endpoint = os.getenv("MATRIXFLOW_MODEL_BASE_URL", "").strip().rstrip("/")
    if not endpoint:
        return None, {"faction": faction["id"], "year": year, "backend": "structured-policy", "used": False}
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions" if endpoint.endswith("/v1") else "/v1/chat/completions"

    model = os.getenv("MATRIXFLOW_MODEL_ALIAS", "matrixflow-civilisation-agent")
    token = os.getenv("MATRIXFLOW_MODEL_TOKEN", "").strip()
    system_prompt = (
        faction.get("prompt", "") +
        "\nYou are making a bounded annual society-budget decision. " +
        "Return only a JSON object with numeric weights research, infrastructure, diplomacy, resilience. " +
        "Each value must be between 0 and 1. Do not request tools, code execution, network access, or external actions. " +
        "Respect the society's technology doctrine and the supplied resources, treaties and physical constraints."
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 180,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(context, sort_keys=True)},
        ],
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
        message = result["choices"][0]["message"]
        text = message.get("content") or ""
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("model response did not contain a JSON policy object")
        policy = _normalise_policy(json.loads(match.group(0)))
        receipt = {
            "faction": faction["id"],
            "year": year,
            "backend": "openai-compatible",
            "model": model,
            "used": True,
            "response_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        return policy, receipt
    except Exception as exc:
        return None, {
            "faction": faction["id"],
            "year": year,
            "backend": "structured-policy-fallback",
            "model": model,
            "used": False,
            "error": type(exc).__name__ + ": " + str(exc)[:160],
        }


def _physics_engagement(left: dict[str, Any], right: dict[str, Any], terrain: float, year: int) -> dict[str, Any]:
    """Abstract fictional vehicle engagement using mass, force, drag and energy."""
    rows = []
    scores = []
    for index, faction in enumerate((left, right)):
        mass = 18000.0 + float(faction.get("infrastructure_level", 0.0)) * 240.0
        engine_power = 72000.0 + float(faction.get("technology_score", 1)) * 4100.0
        protection = 1.0 + float(faction.get("resilience", 1.0)) * 0.12
        supply = float(faction.get("supply", 50.0)) / 100.0
        velocity = 0.0
        distance = 0.0
        drag_coefficient = 0.34 + (1.0 - terrain) * 0.24
        dt = 0.25
        for _ in range(80):
            tractive_force = engine_power / max(3.0, velocity + 3.0)
            drag_force = drag_coefficient * velocity * velocity * 18.0
            acceleration = (tractive_force - drag_force) / mass
            velocity = max(0.0, velocity + acceleration * dt)
            distance += velocity * dt * terrain
        kinetic_energy = 0.5 * mass * velocity * velocity
        endurance = _clamp(supply * protection, 0.15, 1.25)
        score = (distance * 0.7 + kinetic_energy / 12000.0) * endurance
        scores.append(score)
        rows.append({
            "faction_id": faction["id"],
            "vehicle_mass_kg": round(mass, 2),
            "engine_power_w": round(engine_power, 2),
            "final_speed_m_s": round(velocity, 3),
            "travel_distance_m": round(distance, 2),
            "kinetic_energy_j": round(kinetic_energy, 2),
            "structural_protection_factor": round(protection, 3),
            "supply_factor": round(supply, 3),
            "engagement_score": round(score, 2),
        })
    winner = rows[0]["faction_id"] if scores[0] >= scores[1] else rows[1]["faction_id"]
    return {
        "year": year,
        "model": "abstract fixed-step Newtonian vehicle engagement; mass, traction, drag, terrain, energy and supply",
        "terrain_factor": round(terrain, 3),
        "time_step_seconds": 0.25,
        "steps": 80,
        "winner": winner,
        "participants": rows,
    }


def _snapshot(
    year: int,
    factions: list[dict[str, Any]],
    diplomacy: list[dict[str, Any]],
    agents: list[dict[str, Any]],
    events: list[dict[str, Any]],
    conflicts: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "year": year,
        "factions": copy.deepcopy(factions),
        "diplomacy": copy.deepcopy(diplomacy),
        "agents": copy.deepcopy(agents),
        "events": copy.deepcopy(events[-18:]),
        "conflicts": copy.deepcopy(conflicts[-8:]),
    }


def evolve_world(world: dict[str, Any], seed: int, years: int = 30) -> dict[str, Any]:
    if type(years) is not int or years < 1 or years > 100:
        raise ValueError("years must be an integer from 1 to 100")
    result = copy.deepcopy(world)
    factions = copy.deepcopy(result.get("factions", []))
    diplomacy = copy.deepcopy(result.get("diplomacy", []))
    agents = copy.deepcopy(result.get("agents", []))
    events = copy.deepcopy(result.get("events", []))
    if len(factions) != 3 or len(diplomacy) != 3 or not agents:
        raise ValueError("evolution requires three factions, three bilateral relations and structured agents")

    for faction in factions:
        faction.setdefault("infrastructure_level", 10.0)
        faction.setdefault("research_points", 0.0)
        faction.setdefault("discoveries", [])
        faction.setdefault("energy_efficiency", 1.0)
        faction.setdefault("resilience", float(faction.get("values", {}).get("adaptation", 0.5)))
        faction.setdefault("military_readiness", 0.5)

    timeline = [_snapshot(0, factions, diplomacy, agents, events, [])]
    conflicts: list[dict[str, Any]] = []
    model_receipts: list[dict[str, Any]] = []
    decision_count = 0
    discovery_count = 0

    for year in range(1, years + 1):
        year_events: list[dict[str, Any]] = []
        policies: dict[str, dict[str, float]] = {}
        for faction_index, faction in enumerate(factions):
            faction_id = faction["id"]
            default = DEFAULT_POLICY.get(faction_id, DEFAULT_POLICY["silicon"])
            policy = dict(default)
            model_used = False
            # Ask each civilisation's own pre-prompted model strategist every five years.
            if (year - 1) % 5 == 0:
                context = {
                    "year": year,
                    "technology_doctrine": faction.get("doctrine", ""),
                    "technology_score": faction.get("technology_score", 1),
                    "research_level": faction.get("research_level", 1),
                    "resources": faction.get("resources", {}),
                    "supply": faction.get("supply", 50),
                    "population_index": faction.get("population_index", 1000),
                    "diplomacy": [item for item in diplomacy if faction_id in (item["a"], item["b"])],
                    "available_budget_categories": ["research", "infrastructure", "diplomacy", "resilience"],
                }
                candidate, receipt = _model_policy(faction, year, context)
                model_receipts.append(receipt)
                if candidate is not None:
                    policy = candidate
                    model_used = True
            policies[faction_id] = _normalise_policy(policy)

            resources = faction.setdefault("resources", {})
            ore = _clamp(resources.get("ore_index", 50.0), 0.0, 100.0)
            biomass = _clamp(resources.get("biomass_index", 50.0), 0.0, 100.0)
            solar = max(0.0, float(resources.get("solar_potential", 400.0)))
            hydro = max(0.0, float(resources.get("hydro_potential", 200.0)))
            bonus = DOCTRINE_BONUS.get(faction_id, DOCTRINE_BONUS["silicon"])
            research_gain = (0.55 + ore / 125.0 + solar / 1800.0) * bonus["research"]
            research_gain *= 0.7 + policies[faction_id]["research"]
            faction["research_points"] = round(float(faction["research_points"]) + research_gain, 4)
            while faction["research_points"] >= 5.0:
                faction["research_points"] = round(faction["research_points"] - 5.0, 4)
                faction["research_level"] = int(faction.get("research_level", 1)) + 1
                discovery_index = len(faction["discoveries"])
                options = DISCOVERIES.get(faction_id, DISCOVERIES["silicon"])
                if discovery_index < len(options):
                    discovery = options[discovery_index]
                else:
                    discovery = f"Native doctrine refinement {discovery_index + 1}"
                faction["discoveries"].append(discovery)
                discovery_count += 1
                year_events.append({
                    "year": year,
                    "type": "TECHNOLOGY_DISCOVERY",
                    "faction": faction_id,
                    "detail": discovery,
                })

            infrastructure_gain = (
                0.25 + policies[faction_id]["infrastructure"] * 1.4 +
                (hydro / 2500.0) + (solar / 5000.0)
            ) * bonus["infrastructure"]
            faction["infrastructure_level"] = round(float(faction["infrastructure_level"]) + infrastructure_gain, 3)
            faction["energy_efficiency"] = round(
                _clamp(float(faction["energy_efficiency"]) + 0.002 + policies[faction_id]["research"] * 0.003, 0.5, 2.5),
                4,
            )
            faction["resilience"] = round(
                _clamp(float(faction["resilience"]) + policies[faction_id]["resilience"] * 0.012, 0.2, 2.0),
                4,
            )
            faction["military_readiness"] = round(
                _clamp(float(faction["military_readiness"]) + 0.003 + policies[faction_id]["infrastructure"] * 0.004, 0.1, 2.0),
                4,
            )
            supply_delta = (
                policies[faction_id]["resilience"] * 1.3 +
                biomass / 100.0 * 0.45 +
                faction["energy_efficiency"] * 0.30 -
                0.85
            )
            faction["supply"] = round(_clamp(float(faction.get("supply", 50.0)) + supply_delta, 20.0, 100.0), 2)
            growth = 1.0 + max(-0.005, min(0.018, (faction["supply"] - 50.0) / 5000.0))
            faction["population_index"] = int(max(500, faction.get("population_index", 1000) * growth))
            faction["technology_score"] = int(
                faction.get("research_level", 1) +
                faction["infrastructure_level"] // 4 +
                faction["energy_efficiency"] * 2
            )
            resources["ore_index"] = round(_clamp(ore - 0.12 - policies[faction_id]["infrastructure"] * 0.16, 0.0, 100.0), 3)
            resources["biomass_index"] = round(_clamp(biomass - 0.10 + policies[faction_id]["resilience"] * 0.08, 0.0, 100.0), 3)

            if faction_index == 0 or year % 5 == 0:
                strategy = max(policies[faction_id], key=policies[faction_id].get)
                year_events.append({
                    "year": year,
                    "type": "CIVILISATION_POLICY",
                    "faction": faction_id,
                    "detail": f"Prioritised {strategy}; infrastructure {faction['infrastructure_level']:.1f}; technology score {faction['technology_score']}.",
                })

        # Every structured specialist performs a bounded annual job.
        for agent_index, agent in enumerate(agents):
            faction_id = agent["faction_id"]
            action, reason = ROLE_ACTIONS.get(agent["role"], ("support_civilisation", "Support the society's current priorities."))
            policy = policies[faction_id]
            if agent["role"] == "strategist":
                action = "allocate_society_budget"
                reason = "Allocate the annual budget across the four bounded policy categories."
            elif agent["role"] == "scientist":
                reason = "Advance native research using the faction's resources and technology doctrine."
            elif agent["role"] == "engineer":
                reason = "Build infrastructure within measured resource and energy constraints."
            elif agent["role"] == "diplomat":
                reason = "Review treaty opportunities and changes in regional tension."
            elif agent["role"] == "scout":
                reason = "Explore terrain and report resource opportunities to the faction."
            agent["action"] = action
            agent["reasoning_summary"] = reason
            agent["status"] = "completed"
            agent["year"] = year
            agent["decision_source"] = "openai-compatible-model" if agent["role"] == "strategist" and any(
                row.get("faction") == faction_id and row.get("year") == year and row.get("used")
                for row in model_receipts
            ) else "structured-policy"
            base_x, base_y = next(f["capital"] for f in factions if f["id"] == faction_id)
            orbit = 4 + (agent_index % 4) * 3 + year * 0.12
            angle = year * 0.31 + agent_index * 1.71
            agent["position"] = [
                round(_clamp(base_x + math.cos(angle) * orbit, 1, 254), 2),
                round(_clamp(base_y + math.sin(angle) * orbit, 1, 254), 2),
            ]
            decision_count += 1
            year_events.append({
                "year": year,
                "type": "AGENT_ACTION",
                "faction": faction_id,
                "agent": agent["agent_id"],
                "action": action,
                "detail": reason,
            })

        # Diplomacy reacts to resource imbalances, doctrine openness and the AI policies.
        for relation_index, relation in enumerate(diplomacy):
            left = next(f for f in factions if f["id"] == relation["a"])
            right = next(f for f in factions if f["id"] == relation["b"])
            left_policy, right_policy = policies[left["id"]], policies[right["id"]]
            resource_gap = abs(
                float(left["resources"].get("ore_index", 0.0)) -
                float(right["resources"].get("ore_index", 0.0))
            ) / 100.0
            openness = (
                float(left.get("values", {}).get("openness", 0.5)) +
                float(right.get("values", {}).get("openness", 0.5))
            ) / 2.0
            diplomacy_investment = (left_policy["diplomacy"] + right_policy["diplomacy"]) / 2.0
            adaptation_gap = abs(float(left["resilience"]) - float(right["resilience"]))
            tension = float(relation.get("tension", 0.5))
            cooperation = float(relation.get("cooperation", 0.5))
            tension += resource_gap * 0.006 + adaptation_gap * 0.004 + _noise(seed, year, relation_index) * 0.004
            tension -= openness * 0.004 + diplomacy_investment * 0.012
            cooperation += openness * 0.004 + diplomacy_investment * 0.014
            cooperation -= tension * 0.004 + resource_gap * 0.003
            if year % 5 == 0 and cooperation > 0.50:
                cooperation += 0.015
                tension -= 0.012
            relation["tension"] = round(_clamp(tension, 0.02, 0.98), 3)
            relation["cooperation"] = round(_clamp(cooperation, 0.02, 0.98), 3)
            if relation["cooperation"] >= 0.70 and relation["tension"] < 0.48:
                status = "strategic alliance"
            elif relation["cooperation"] >= 0.57 and relation["tension"] < 0.68:
                status = "trade and research pact"
            elif relation["tension"] >= 0.72:
                status = "armed rivalry"
            else:
                status = "guarded relations"
            if relation.get("status") != status:
                relation["status"] = status
                year_events.append({
                    "year": year,
                    "type": "DIPLOMACY_CHANGE",
                    "factions": [relation["a"], relation["b"]],
                    "status": status,
                    "detail": f"Cooperation {relation['cooperation']:.3f}; tension {relation['tension']:.3f}.",
                })
            if relation["tension"] >= 0.72 and year % 6 == 0:
                terrain = 0.72 + ((seed + year + relation_index * 7) % 24) / 100.0
                battle = _physics_engagement(left, right, terrain, year)
                battle["factions"] = [left["id"], right["id"]]
                battle["status"] = "abstract physics engagement"
                conflicts.append(battle)
                relation["tension"] = round(max(0.35, relation["tension"] - 0.16), 3)
                year_events.append({
                    "year": year,
                    "type": "PHYSICS_ENGAGEMENT",
                    "factions": [left["id"], right["id"]],
                    "winner": battle["winner"],
                    "detail": f"Abstract Newtonian engagement resolved; winner {battle['winner']}.",
                })

        events.extend(year_events)
        timeline.append(_snapshot(year, factions, diplomacy, agents, events, conflicts))

    result["factions"] = factions
    result["diplomacy"] = diplomacy
    result["agents"] = agents
    result["events"] = events
    result["conflicts"] = conflicts
    used_calls = sum(1 for row in model_receipts if row.get("used"))
    result["timeline"] = timeline
    result["evolution"] = {
        "status": "completed",
        "simulated_years": years,
        "snapshots": len(timeline),
        "structured_agent_decisions": decision_count,
        "technology_discoveries": discovery_count,
        "physics_engagements": len(conflicts),
        "model_calls_attempted": len(model_receipts),
        "model_calls_used": used_calls,
        "model_backend": "openai-compatible MatrixFlow endpoint" if used_calls else "structured-policy baseline",
        "model_receipts": model_receipts,
        "deterministic_seed": seed,
        "physics_scope": "abstract Newtonian vehicle engagements; the terrain/climate field is deterministic and is not a scientific-grade CFD solver",
    }
    return result


def self_test() -> None:
    factions = [
        {
            "id": "crystalline", "name": "Crystalline Commonwealth",
            "doctrine": "FP4 logic, lattices and cache-local execution",
            "prompt": "Prefer FP4 circuits and deterministic computation.",
            "capital": [44, 48], "values": {"openness": 0.72, "adaptation": 0.48},
            "resources": {"ore_index": 70, "biomass_index": 60, "solar_potential": 500, "hydro_potential": 230},
            "research_level": 2, "technology_score": 5, "supply": 65, "population_index": 9000,
        },
        {
            "id": "silicon", "name": "Silicon Federation",
            "doctrine": "Conventional compute and neural models",
            "prompt": "Prefer conventional software and neural reasoning.",
            "capital": [212, 48], "values": {"openness": 0.61, "adaptation": 0.56},
            "resources": {"ore_index": 55, "biomass_index": 67, "solar_potential": 620, "hydro_potential": 180},
            "research_level": 2, "technology_score": 5, "supply": 62, "population_index": 9400,
        },
        {
            "id": "morphic", "name": "Morphic Collective",
            "doctrine": "Adaptive embodied and event-driven intelligence",
            "prompt": "Prefer adaptive swarm coordination and resilience.",
            "capital": [128, 212], "values": {"openness": 0.67, "adaptation": 0.86},
            "resources": {"ore_index": 48, "biomass_index": 83, "solar_potential": 430, "hydro_potential": 260},
            "research_level": 2, "technology_score": 5, "supply": 70, "population_index": 8800,
        },
    ]
    diplomacy = [
        {"a": "crystalline", "b": "silicon", "cooperation": 0.58, "tension": 0.74, "status": "armed rivalry"},
        {"a": "crystalline", "b": "morphic", "cooperation": 0.62, "tension": 0.63, "status": "guarded relations"},
        {"a": "silicon", "b": "morphic", "cooperation": 0.60, "tension": 0.66, "status": "guarded relations"},
    ]
    agents = []
    for faction in factions:
        for role in ROLE_ACTIONS:
            agents.append({
                "agent_id": faction["id"] + "-" + role,
                "faction_id": faction["id"],
                "role": role,
                "system_prompt": faction["prompt"],
                "position": list(faction["capital"]),
                "worker_id": "worker-01",
                "action": "initialise",
                "reasoning_summary": "Initial test agent.",
                "status": "ready",
            })
    base = {"factions": factions, "diplomacy": diplomacy, "agents": agents, "events": []}
    first = evolve_world(base, 20261230, years=12)
    second = evolve_world(base, 20261230, years=12)
    assert len(first["timeline"]) == 13
    assert len(first["agents"]) == 15
    assert first["evolution"]["structured_agent_decisions"] == 180
    assert first["timeline"][-1]["year"] == 12
    assert first["factions"] != factions
    assert first["evolution"]["model_calls_used"] == 0
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["evolution"]["physics_engagements"] >= 1
    print("THREE_CIVILIZATIONS_EVOLUTION_SELF_TEST_PASS")
    print(json.dumps(first["evolution"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("self-test",))
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()


if __name__ == "__main__":
    main()
