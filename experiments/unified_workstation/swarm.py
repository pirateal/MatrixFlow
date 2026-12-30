#!/usr/bin/env python3
"""Persistent MatrixFlow six-role agent swarm with full SHA-256 handovers."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path


class SwarmOrchestrator:
    def __init__(self, state_file: Path, roles: tuple[str, ...]):
        if len(roles) < 2 or len(set(roles)) != len(roles):
            raise ValueError("Swarm roles must be a unique ordered sequence.")
        self.state_file = Path(state_file)
        self.roles = tuple(roles)
        self.lock = threading.RLock()
        self.state = self._empty_state()
        self._load()

    def _empty_state(self) -> dict:
        return {
            "protocol": "matrixflow-swarm-state-v1",
            "active": False,
            "status": "idle",
            "run_id": None,
            "current_agent": None,
            "round_robin_cursor": 0,
            "role_order": list(self.roles),
            "stats": {
                "runs_started": 0, "runs_completed": 0, "runs_failed": 0,
                "tasks_assigned_total": 0, "tasks_completed_total": 0,
                "handover_total": 0, "tool_calls_total": 0,
                "total_agent_seconds": 0.0, "queue_depth": 0
            },
            "agents": {
                role: {"state": "idle", "tasks_completed": 0, "tool_calls": 0,
                       "total_seconds": 0.0, "last_run_id": None}
                for role in self.roles
            },
            "tasks": [],
            "handovers": [],
            "error": None,
            "updated_at": time.time()
        }

    def schedule(self, cursor: int) -> list[str]:
        if isinstance(cursor, bool) or not isinstance(cursor, int):
            raise ValueError("Round-robin cursor must be an integer.")
        start = cursor % len(self.roles)
        return [self.roles[(start + offset) % len(self.roles)]
                for offset in range(len(self.roles))]

    @staticmethod
    def handover_packet(run_id: str, sequence: int, from_agent: str,
                        to_agent: str, payload: str, payload_kind: str) -> dict:
        if not isinstance(payload, str):
            raise ValueError("Handover payload must be text.")
        encoded = payload.encode("utf-8")
        return {
            "handover_id": f"{run_id}:{sequence}",
            "sequence": sequence,
            "from_agent": from_agent,
            "to_agent": to_agent,
            "payload_kind": payload_kind,
            "payload": payload,
            "payload_bytes": len(encoded),
            "payload_sha256": hashlib.sha256(encoded).hexdigest(),
            "full_payload": True,
            "created_at": time.time()
        }

    def _save_locked(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_file.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8"
        )
        os.replace(temporary, self.state_file)

    def _load(self) -> None:
        if not self.state_file.is_file():
            return
        try:
            loaded = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict) or loaded.get("protocol") != "matrixflow-swarm-state-v1":
                return
            state = self._empty_state()
            state.update(loaded)
            state["role_order"] = list(self.roles)
            defaults = self._empty_state()["agents"]
            prior = state.get("agents") if isinstance(state.get("agents"), dict) else {}
            state["agents"] = {
                role: {**defaults[role], **(prior.get(role) if isinstance(prior.get(role), dict) else {})}
                for role in self.roles
            }
            if state.get("active"):
                state["active"] = False
                state["status"] = "interrupted"
                state["current_agent"] = None
                state["error"] = "Workstation restarted while a swarm run was active."
                for agent in state["agents"].values():
                    if agent.get("state") == "running":
                        agent["state"] = "interrupted"
                for task in state.get("tasks", []):
                    if task.get("state") == "running":
                        task["state"] = "interrupted"
                state["stats"]["queue_depth"] = 0
            self.state = state
            with self.lock:
                self._save_locked()
        except (OSError, ValueError, TypeError, KeyError):
            self.state = self._empty_state()

    def snapshot(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.state, ensure_ascii=False))

    def _mutate(self, callback) -> None:
        with self.lock:
            callback(self.state)
            self.state["updated_at"] = time.time()
            self._save_locked()

    def run(self, model: str, prompt: str, model_status, run_expert) -> dict:
        models = model_status()
        installed = {item["name"] for item in models.get("models", []) if item.get("installed")}
        if not isinstance(model, str) or model not in installed:
            raise RuntimeError("Model is not installed. Pull it from the Models panel first.")

        with self.lock:
            if self.state.get("active"):
                raise RuntimeError("A MatrixFlow swarm run is already active.")
            cursor = int(self.state.get("round_robin_cursor", 0))
            schedule = self.schedule(cursor)
            run_id = "swarm-" + str(time.time_ns())
            self.state["active"] = True
            self.state["status"] = "running"
            self.state["run_id"] = run_id
            self.state["started_at"] = time.time()
            self.state["current_agent"] = None
            self.state["round_robin_cursor"] = (cursor + 1) % len(self.roles)
            self.state["error"] = None
            self.state["tasks"] = []
            self.state["handovers"] = []
            self.state["stats"]["runs_started"] += 1
            self.state["stats"]["tasks_assigned_total"] += len(schedule)
            self.state["stats"]["queue_depth"] = len(schedule)
            for role in self.roles:
                self.state["agents"][role]["state"] = "idle"
                self.state["agents"][role]["last_run_id"] = run_id
            self.state["updated_at"] = time.time()
            self._save_locked()

        results = []
        previous_role = "operator"
        previous_output = prompt
        current_role = None
        current_task_id = None
        started = time.perf_counter()
        try:
            for sequence, role in enumerate(schedule, start=1):
                current_role = role
                packet = self.handover_packet(
                    run_id, sequence, previous_role, role, previous_output,
                    "operator_request" if sequence == 1 else "agent_output"
                )
                current_task_id = f"{run_id}-task-{sequence}"
                task = {
                    "task_id": current_task_id, "sequence": sequence,
                    "role": role, "model": model, "state": "running",
                    "handover_id": packet["handover_id"], "assigned_at": time.time(),
                    "started_at": time.time(), "elapsed_seconds": None,
                    "tool_calls": 0, "output": ""
                }

                def begin(state):
                    state["handovers"].append(packet)
                    state["stats"]["handover_total"] += 1
                    state["tasks"].append(task)
                    state["current_agent"] = role
                    state["agents"][role]["state"] = "running"
                    state["stats"]["queue_depth"] = max(0, len(schedule) - sequence)

                self._mutate(begin)
                if sequence == 1:
                    transfer = "Complete operator request (source task):\n\n" + previous_output
                else:
                    transfer = (
                        f"Complete handover from {previous_role} to {role}. "
                        f"Packet {packet['handover_id']} SHA-256={packet['payload_sha256']} "
                        f"bytes={packet['payload_bytes']}. The complete previous-agent "
                        f"output follows without summarisation or truncation:\n\n{previous_output}"
                    )
                agent_prompt = (
                    f"MatrixFlow six-agent swarm {run_id}, turn {sequence}/{len(schedule)}. "
                    f"You are the {role} specialist assigned by round-robin.\n\n"
                    + transfer
                    + "\n\nContinue the shared task; do not restart from scratch. "
                      "Use approved repository and system tools when relevant. Clearly "
                      "distinguish validated, measured, implemented and proposed work. "
                      "Write durable notes only in your own isolated workspace. Your "
                      "complete final response becomes the next specialist's handover."
                )
                task_started = time.perf_counter()
                result = run_expert(role, model, agent_prompt)
                elapsed = time.perf_counter() - task_started
                output = str(result.get("content", ""))
                result["elapsed_seconds"] = round(elapsed, 4)
                result["sequence"] = sequence
                results.append(result)
                previous_role = role
                previous_output = output

                def finish(state):
                    for item in state["tasks"]:
                        if item["task_id"] == current_task_id:
                            item["state"] = "completed"
                            item["elapsed_seconds"] = round(elapsed, 4)
                            item["tool_calls"] = int(result.get("tool_calls", 0))
                            item["output"] = output
                            item["output_bytes"] = len(output.encode("utf-8"))
                            item["completed_at"] = time.time()
                            break
                    agent = state["agents"][role]
                    agent["state"] = "completed"
                    agent["tasks_completed"] += 1
                    agent["tool_calls"] += int(result.get("tool_calls", 0))
                    agent["total_seconds"] = round(agent["total_seconds"] + elapsed, 4)
                    state["stats"]["tasks_completed_total"] += 1
                    state["stats"]["tool_calls_total"] += int(result.get("tool_calls", 0))
                    state["stats"]["total_agent_seconds"] = round(
                        state["stats"]["total_agent_seconds"] + elapsed, 4
                    )
                    state["current_agent"] = None

                self._mutate(finish)

            elapsed_total = time.perf_counter() - started

            def complete(state):
                state["active"] = False
                state["status"] = "completed"
                state["current_agent"] = None
                state["stats"]["runs_completed"] += 1
                state["stats"]["queue_depth"] = 0
                state["last_run_elapsed_seconds"] = round(elapsed_total, 4)
                state["completed_at"] = time.time()

            self._mutate(complete)
            return {"ok": True, "run_id": run_id, "results": results, "state": self.snapshot()}
        except Exception as exc:
            def fail(state):
                state["active"] = False
                state["status"] = "failed"
                state["current_agent"] = None
                state["error"] = type(exc).__name__ + ": " + str(exc)[:500]
                state["stats"]["runs_failed"] += 1
                state["stats"]["queue_depth"] = 0
                if current_role:
                    state["agents"][current_role]["state"] = "failed"
                if current_task_id:
                    for item in state["tasks"]:
                        if item["task_id"] == current_task_id and item["state"] == "running":
                            item["state"] = "failed"
                            item["error"] = state["error"]
                            item["completed_at"] = time.time()
                            break
            self._mutate(fail)
            raise
