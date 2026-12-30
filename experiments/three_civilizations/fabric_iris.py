#!/usr/bin/env python3
"""Read-only, evidence-backed MatrixFlow Iris telemetry.

The Iris is a protected observer model. It reports only counters and receipts
already produced by the live run. Logical task replication is not physical RAID.
"""
from __future__ import annotations

from typing import Any


def build_iris(world: dict[str, Any]) -> dict[str, Any]:
    mesh = world.get("mesh", {})
    compute = world.get("compute", {})
    worker_count = int(mesh.get("worker_count", 0))
    routes = int(mesh.get("verified_directed_edges", 0))
    expected_routes = int(mesh.get("expected_directed_edges", 0))
    tiles = int(compute.get("primary_tile_count", 0))
    replicas = int(compute.get("redundant_tile_copies", 0))
    pairs = int(compute.get("redundant_result_pairs_exact", 0))
    fallbacks = int(compute.get("replica_fallbacks", 0))
    task_results = int(compute.get("tile_results_hash_verified", 0))
    task_expected = int(compute.get("tile_results_expected", 0))
    generation = int(mesh.get("generation", 0))
    degraded = bool(mesh.get("generation_degraded", False))
    return {
        "schema": "matrixflow.fabric-iris.v1",
        "protected": True,
        "mutable_by_world_agents": False,
        "observation_only": True,
        "controller": {
            "count": 1,
            "generation": generation,
            "degraded": degraded,
            "status": "DEGRADED" if degraded else "RUN_GENERATION_REPORTED",
        },
        "workers": {
            "registered": worker_count,
            "expected": 16,
            "all_registered": worker_count == 16,
            "inventory_receipts": int(mesh.get("worker_bundles_verified", 0)),
        },
        "communications": {
            "verified_directed_routes": routes,
            "expected_directed_routes": expected_routes,
            "all_routes_verified": routes == expected_routes and expected_routes > 0,
            "transport": mesh.get("transport", "not reported"),
            "topology": "controller-routed logical overlay",
        },
        "replication": {
            "factor": int(compute.get("replication_factor", 0)),
            "primary_tiles": tiles,
            "replica_tasks": replicas,
            "expected_task_copies": tiles + replicas,
            "verified_task_results": task_results,
            "expected_task_results": task_expected,
            "exact_primary_replica_pairs": pairs,
            "replica_fallbacks": fallbacks,
            "integrity": "PASS" if task_results == task_expected and pairs == tiles else "INCOMPLETE",
            "storage_semantics": "independent worker recomputation and SHA-256 receipts; not block-level RAID",
        },
        "storage": {
            "runner_disk": "ephemeral per-runner storage",
            "durable_run_record": "GitHub Actions artifact, subject to retention policy",
            "physical_raid_detected": False,
            "raid_status": "NOT CLAIMED — no shared RAID controller or block device is provisioned by this workflow",
        },
        "handover": {
            "replica_fallbacks": fallbacks,
            "controller_failover_qualified": False,
            "durable_inflight_queue_qualified": False,
            "note": "Task-level replica selection is measured; controller failover and durable queue recovery remain separate qualification gates.",
        },
        "agent_access": {
            "world_agents_can_read": True,
            "world_agents_can_mutate": False,
            "control_plane_writable_from_world": False,
        },
    }


def self_test() -> None:
    world = {
        "mesh": {
            "worker_count": 16, "expected_directed_edges": 240,
            "verified_directed_edges": 240, "worker_bundles_verified": 16,
            "generation": 1, "generation_degraded": False,
            "transport": "test transport",
        },
        "compute": {
            "primary_tile_count": 64, "redundant_tile_copies": 64,
            "replication_factor": 2, "redundant_result_pairs_exact": 64,
            "replica_fallbacks": 0, "tile_results_hash_verified": 128,
            "tile_results_expected": 128,
        },
    }
    iris = build_iris(world)
    assert iris["protected"] and not iris["mutable_by_world_agents"]
    assert iris["communications"]["all_routes_verified"]
    assert iris["replication"]["integrity"] == "PASS"
    assert iris["storage"]["physical_raid_detected"] is False
    assert not iris["handover"]["controller_failover_qualified"]
    print("MATRIXFLOW_FABRIC_IRIS_SELF_TEST_PASS")


if __name__ == "__main__":
    self_test()
