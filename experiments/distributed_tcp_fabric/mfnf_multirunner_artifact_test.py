#!/usr/bin/env python3
"""Three-job, multi-runner artifact transport test for durable MFNF tiles.

The worker receives only the task artifact. The lease token and SQLite state
remain in coordinator-only artifacts and are restored by the commit job.
This validates cross-runner execution, not a live socket/TLS path.
"""
from __future__ import annotations

import argparse
import base64
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments" / "network_controller"))

from durable_task_queue import DurableTaskQueue
from mfnf_durable_session import (
    commit_worker_session_result, compute_task_record, task_record_from_lease,
)
from mfnf_durable_task_bridge import enqueue_tile, verify_completed_tile
from mfnf_tile_envelope import TileEnvelope
from mfnf_two_worker_tile import pack_i4

WORKER_ID = "worker-artifact-runner"


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args) -> None:
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    queue = DurableTaskQueue(root / "tasks.sqlite")
    envelope = TileEnvelope(
        session_id="gha-multi-runner", task_id="gha-tile-0001",
        source_worker="coordinator", destination_worker=WORKER_ID,
        sequence=1, tensor_id="gha-tensor", tile_index=(0, 0, 0),
        dtype="int4", shape=(2, 2, 2),
        payload=pack_i4((1, 2, 3, 4, 5, 6, 7, 7)),
    )
    enqueue_tile(queue, envelope)
    lease = queue.claim(WORKER_ID, queue_name=WORKER_ID, lease_seconds=600)
    if lease is None:
        raise RuntimeError("coordinator failed to claim the queued tile")

    task_record = task_record_from_lease(lease, WORKER_ID)
    write_json(root / "task" / "task.json", task_record)

    # This artifact is consumed only by the coordinator commit job.
    private_lease = {
        "task_id": lease["task_id"],
        "task_type": lease["task_type"],
        "lease_owner": lease["lease_owner"],
        "lease_token": lease["lease_token"],
        "payload_b64": base64.b64encode(lease["payload"]).decode("ascii"),
    }
    write_json(root / "lease.json", private_lease)
    # Persist the WAL contents into the database before it crosses runners.
    with sqlite3.connect(root / "tasks.sqlite") as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    print(json.dumps({"prepared": lease["task_id"], "worker": WORKER_ID}))


def execute(args) -> None:
    task = read_json(Path(args.task))
    result = compute_task_record(task, WORKER_ID)
    write_json(Path(args.output), result)
    print(json.dumps({"executed": result["task_id"], "worker": WORKER_ID}))


def commit(args) -> None:
    root = Path(args.input)
    queue = DurableTaskQueue(root / "tasks.sqlite")
    private_lease = read_json(root / "lease.json")
    lease = {
        "task_id": private_lease["task_id"],
        "task_type": private_lease["task_type"],
        "lease_owner": private_lease["lease_owner"],
        "lease_token": private_lease["lease_token"],
        "payload": base64.b64decode(private_lease["payload_b64"], validate=True),
    }
    result_record = read_json(Path(args.result))
    committed = commit_worker_session_result(
        queue, lease, WORKER_ID, result_record
    )
    envelope = TileEnvelope.decode(lease["payload"])
    verified = verify_completed_tile(queue, lease["task_id"], envelope)
    if committed["values"] != [19, 20, 43, 46] or not verified["verified"]:
        raise RuntimeError("multi-runner result verification failed")
    print(json.dumps({
        "committed": committed["task_id"],
        "values": committed["values"],
        "result_sha256": committed["result_sha256"],
        "verified": verified["verified"],
    }, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--output", required=True)
    p.set_defaults(func=prepare)
    p = sub.add_parser("execute")
    p.add_argument("--task", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=execute)
    p = sub.add_parser("commit")
    p.add_argument("--input", required=True)
    p.add_argument("--result", required=True)
    p.set_defaults(func=commit)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
