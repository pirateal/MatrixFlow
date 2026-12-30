#!/usr/bin/env python3
"""Build a durable, privacy-minimised snapshot of qualified runner cohorts.

This is a cohort history, not a live presence registry: GitHub-hosted VMs are
ephemeral and the workflow jobs have ended by the time the snapshot is saved.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

MAX_COHORTS = 25
REQUIRED_ARCHES = {"x86_64", "arm64"}
PROFILE_FIELDS = {
    "worker_id", "slot", "architecture", "cpu_count", "memory_mb",
    "l3_bytes", "runner_os", "runner_arch", "github_run_id",
    "github_run_attempt",
}


def load_profiles(directory: Path) -> list[dict]:
    profiles = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]
    if len(profiles) != 4:
        raise ValueError(f"expected exactly four runner profiles, got {len(profiles)}")
    ids = [str(p.get("worker_id", "")) for p in profiles]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("worker identities must be non-empty and unique")
    arches = {p.get("architecture") for p in profiles}
    if not REQUIRED_ARCHES.issubset(arches):
        raise ValueError(f"cohort must include x86_64 and arm64, got {arches}")
    for p in profiles:
        if int(p.get("cpu_count", 0)) < 1 or int(p.get("memory_mb", 0)) < 512:
            raise ValueError(f"invalid hardware profile for {p.get('worker_id')}")
        if int(p.get("l3_bytes", 0)) < 0:
            raise ValueError(f"invalid L3 cache size for {p.get('worker_id')}")
    return profiles


def build_snapshot(profiles: list[dict], previous: dict | None = None,
                   observed_at: str | None = None) -> dict:
    if len(profiles) != 4:
        raise ValueError(f"expected exactly four runner profiles, got {len(profiles)}")
    arches = {p.get("architecture") for p in profiles}
    if not REQUIRED_ARCHES.issubset(arches):
        raise ValueError(f"cohort must include x86_64 and arm64, got {arches}")
    ids = [str(p.get("worker_id", "")) for p in profiles]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("worker identities must be non-empty and unique")
    run_ids = {str(p.get("github_run_id", "")) for p in profiles}
    attempts = {str(p.get("github_run_attempt", "1")) for p in profiles}
    if len(run_ids) != 1 or "" in run_ids or len(attempts) != 1:
        raise ValueError("all profiles must belong to one GitHub run and attempt")
    workers = []
    for p in profiles:
        workers.append({
            key: p[key] for key in PROFILE_FIELDS if key in p
        } | {"lifecycle": "observed_not_live"})
    cohort = {
        "run_id": next(iter(run_ids)),
        "run_attempt": next(iter(attempts)),
        "observed_at": observed_at or datetime.now(timezone.utc).isoformat(),
        "worker_count": len(workers),
        "architectures": sorted({w["architecture"] for w in workers}),
        "workers": sorted(workers, key=lambda w: w["worker_id"]),
    }
    history = list((previous or {}).get("cohorts", []))
    if history and history[-1].get("run_id") == cohort["run_id"] and history[-1].get("run_attempt") == cohort["run_attempt"]:
        history[-1] = cohort
    else:
        history.append(cohort)
    history = history[-MAX_COHORTS:]
    return {
        "schema_version": 1,
        "purpose": "durable_history_of_qualified_ephemeral_runner_cohorts",
        "updated_at": cohort["observed_at"],
        "cohort_count": len(history),
        "latest_cohort": cohort,
        "cohorts": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles-dir", type=Path, default=Path("profiles"))
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runner-pool-state.json"))
    parser.add_argument("--observed-at")
    args = parser.parse_args()
    profiles = load_profiles(args.profiles_dir)
    previous = None
    if args.previous and args.previous.exists():
        previous_text = args.previous.read_text().strip()
        # Tolerate the literal backslash-n suffix written by the first prototype.
        if previous_text.endswith(chr(92) + "n"):
            previous_text = previous_text[:-2]
        previous = json.loads(previous_text)
    state = build_snapshot(profiles, previous, args.observed_at)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(state, indent=2, sort_keys=True) + chr(10))
    print(f"MATRIXFLOW_POOL_SNAPSHOT_READY run={state['latest_cohort']['run_id']} "
          f"workers={state['latest_cohort']['worker_count']} history={state['cohort_count']}")


if __name__ == "__main__":
    main()
