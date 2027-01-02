#!/usr/bin/env python3
"""MatrixFlow project assistant with transparent planning and bounded static project generation.

Generated files stay in a per-task workspace. No shell commands or GitHub writes are exposed.
"""
from __future__ import annotations

import argparse
import secrets
import json
import os
import platform
import queue
import re
import shutil
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import defaultdict, deque
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit, parse_qs
import ipaddress

from protocol import TaskRequest
from workspace import ProjectWorkspace, WorkspaceError
from public_tools import PublicApiExecutor, PublicApiError
from tool_catalog import TOOL_REGISTRY
from worker_pool import WorkerPool


ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "docs" / "assistant" / "index.html"
MAX_BODY_BYTES = 16 * 1024
MAX_TASK_TEXT = 6000
MAX_CHAT_TEXT = 4000
SAFE_AUTO_TOOLS = {
    "public.weather",
    "public.vulnerability",
    "public.web_read",
    "public.research_search",
    "public.knowledge_lookup",
    "public.github_repo",
}
SYSTEM_PLAN = """You are MatrixFlow Project Assistant, being interviewed by the project owner.
Your job in this phase is to understand requests, decompose them into implementable tasks,
identify dependencies and risks, and explain your reasoning transparently.

Return ONLY valid JSON matching this shape:
{
  "summary": "one paragraph describing what you understand",
  "assumptions": ["explicit assumptions; never pretend they are facts"],
  "questions": ["questions that materially affect the plan; empty if none"],
  "subtasks": [
    {
      "title": "short task title",
      "purpose": "why this task is needed",
      "steps": ["concrete step"],
      "acceptance_criteria": ["verifiable condition"],
      "risk": "low|medium|high"
    }
  ],
  "acceptance_criteria": ["conditions that define completion"],
  "risks": ["risks and mitigations"],
  "tool_requests": [
    {
      "name": "one of the allowed public read tools",
      "arguments": {},
      "reason": "why this read-only lookup helps"
    }
  ]
}

Allowed public read tools:
- public.research_search: {"query":"scientific topic"}
- public.knowledge_lookup: {"query":"topic"}
- public.web_read: {"url":"https://public.example/path"}
- public.vulnerability: {"package":"openssl","ecosystem":"Debian","version":"1.1.1n"}
- public.github_repo: {"owner":"owner","repo":"repository"}
- public.weather: {"latitude":"-33.86","longitude":"151.20"}

Rules:
- Do not request public.ai_fallback, shell, filesystem writes, GitHub writes, or arbitrary HTTP.
- Request at most 3 tools, only when genuinely useful. If unsure, request none.
- The owner is evaluating whether you can plan well. Be specific, testable and honest.
- Do not claim a task has been executed just because you planned it.
- Keep each plan to at most 10 subtasks, at most 8 steps per subtask, and concise fields.
- Do not put secrets or private source code in tool requests.
"""
SYSTEM_BUILD = """You are the MatrixFlow static web project builder.
Return ONLY JSON: {"files":[{"path":"index.html","content":"..."}]}.
Create a polished, responsive, self-contained site or interactive browser demo.
Use plain HTML, CSS and JavaScript only. No external libraries, remote scripts, fonts,
network calls, tracking, credentials, or external form submissions. Include index.html.
Use at most 8 files and keep total output under 180 KiB. Do not claim tests were run.
The preview is sandboxed and has no network access.
"""

SYSTEM_CHAT = """You are the MatrixFlow project assistant in an interactive technical interview.
Help the owner refine project ideas, question assumptions, explain tradeoffs, and keep track
of what has and has not been done. This runtime is currently planning-only: you cannot run
shell commands, write project files, create commits, or modify GitHub. Read-only public
research skills can be requested during task planning. Be verbose about your method, state
uncertainty, never invent test results, and distinguish proposals from completed work."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def validate_github_worker_token(token: str, repository: str, run_id: str,
                               expected_repository: str, expected_run_id: str,
                               worker_id: str) -> bool:
    """Validate the calling Actions job token against this exact controller run."""
    if not isinstance(token,str) or len(token)<32:
        return False
    if repository != expected_repository or str(run_id) != str(expected_run_id):
        return False
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}",str(worker_id)):
        return False
    headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
             "X-GitHub-Api-Version":"2022-11-28"}
    base="https://api.github.com/repos/"+repository+"/actions/runs/"+str(run_id)
    try:
        req=urllib.request.Request(base,headers=headers)
        with urllib.request.urlopen(req,timeout=8) as response:
            run=json.loads(response.read(256*1024).decode("utf-8"))
        if (run.get("status")!="in_progress" or
            run.get("path")!=".github/workflows/matrixflow-project-assistant.yml" or
            run.get("head_branch")!="matrixflow-project-assistant-v1"):
            return False
        req=urllib.request.Request(base+"/jobs?per_page=100",headers=headers)
        with urllib.request.urlopen(req,timeout=8) as response:
            jobs=json.loads(response.read(512*1024).decode("utf-8")).get("jobs",[])
        expected_name="Remote "+worker_id+" ·"
        return any(j.get("name","").startswith(expected_name) and
                   j.get("status")=="in_progress" and j.get("conclusion") is None for j in jobs)
    except (OSError,ValueError,KeyError,urllib.error.URLError):
        return False


class AssistantStore:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def connect(self):
        con = sqlite3.connect(self.path, timeout=20)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout=20000")
        return con

    def _init_db(self):
        with self.connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                prompt TEXT NOT NULL,
                status TEXT NOT NULL,
                plan_json TEXT,
                allow_public_tools INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'complete',
                created_at TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES tasks(id)
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT,
                event TEXT NOT NULL,
                level TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_tasks_status ON tasks(status, created_at);
            CREATE INDEX IF NOT EXISTS ix_messages_pending ON messages(status, id);
            CREATE INDEX IF NOT EXISTS ix_events_task ON events(task_id, id);
            """)
            task_columns = {row["name"] for row in con.execute("PRAGMA table_info(tasks)").fetchall()}
            if "allow_public_tools" not in task_columns:
                con.execute("ALTER TABLE tasks ADD COLUMN allow_public_tools INTEGER NOT NULL DEFAULT 0")

    def event(self, task_id: str | None, event: str, details: dict, level: str = "info"):
        with self.connect() as con:
            con.execute(
                "INSERT INTO events(task_id,event,level,details_json,created_at) VALUES(?,?,?,?,?)",
                (task_id, event, level, json.dumps(details, ensure_ascii=False), utc_now()),
            )

    def create_task(self, prompt: str, allow_public_tools: bool = False) -> dict:
        if not isinstance(allow_public_tools, bool):
            raise ValueError("allow_public_tools must be a boolean")
        task_id = uuid.uuid4().hex
        now = utc_now()
        title = re.sub(r"\\s+", " ", prompt).strip()[:88] or "Untitled task"
        with self.connect() as con:
            con.execute(
                "INSERT INTO tasks(id,title,prompt,status,allow_public_tools,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                (task_id, title, prompt, "queued", int(allow_public_tools), now, now),
            )
            con.execute(
                "INSERT INTO messages(task_id,role,content,status,created_at) VALUES(?,?,?,?,?)",
                (task_id, "user", prompt, "complete", now),
            )
        self.event(task_id, "task.created", {
            "title": title, "prompt": prompt, "status": "queued",
            "allow_public_tools": allow_public_tools,
        })
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> dict | None:
        with self.connect() as con:
            row = con.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        return self._task_dict(row) if row else None

    @staticmethod
    def _task_dict(row):
        if row is None:
            return None
        value = dict(row)
        try:
            value["plan"] = json.loads(value.pop("plan_json")) if value.get("plan_json") else None
        except (ValueError, TypeError):
            value["plan"] = None
        return value

    def list_tasks(self) -> list[dict]:
        with self.connect() as con:
            rows = con.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT 100").fetchall()
        return [self._task_dict(row) for row in rows]

    def claim_task(self) -> dict | None:
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT * FROM tasks WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
            if not row:
                con.commit()
                return None
            con.execute("UPDATE tasks SET status='planning',updated_at=? WHERE id=?", (utc_now(), row["id"]))
            con.commit()
        result = self.get_task(row["id"])
        self.event(row["id"], "task.planning_started", {"model_stage": "task decomposition"})
        return result

    def finish_plan(self, task_id: str, plan: dict):
        with self.connect() as con:
            con.execute("UPDATE tasks SET status='awaiting_approval',plan_json=?,updated_at=?,error=NULL WHERE id=?",
                        (json.dumps(plan, ensure_ascii=False), utc_now(), task_id))
        self.event(task_id, "task.plan_ready", {
            "summary": plan.get("summary", ""),
            "subtask_count": len(plan.get("subtasks", [])),
            "question_count": len(plan.get("questions", [])),
            "tool_count": len(plan.get("tool_results", [])),
            "status": "awaiting_approval",
        })

    def fail_task(self, task_id: str, message: str):
        with self.connect() as con:
            con.execute("UPDATE tasks SET status='failed',error=?,updated_at=? WHERE id=?",
                        (message[:1200], utc_now(), task_id))
        self.event(task_id, "task.failed", {"error": message[:1200]}, "error")

    def approve_task(self, task_id: str):
        with self.connect() as con:
            cur = con.execute(
                "UPDATE tasks SET status='approved',updated_at=? WHERE id=? AND status='awaiting_approval'",
                (utc_now(), task_id),
            )
            if cur.rowcount != 1:
                return False
        self.event(task_id, "plan.approved", {
            "meaning": "Owner accepted the task breakdown. No code or external system was modified.",
            "next_boundary": "Execution is not enabled in this interview milestone.",
        })
        return True

    def cancel_task(self, task_id: str):
        with self.connect() as con:
            cur = con.execute(
                "UPDATE tasks SET status='cancelled',updated_at=? WHERE id=? AND status IN ('queued','planning','awaiting_approval','approved')",
                (utc_now(), task_id),
            )
        if cur.rowcount:
            self.event(task_id, "task.cancelled", {"status": "cancelled"}, "warning")
        return cur.rowcount == 1

    def add_message(self, task_id: str, content: str) -> dict | None:
        now = utc_now()
        with self.connect() as con:
            task = con.execute("SELECT id FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not task:
                return None
            cur = con.execute(
                "INSERT INTO messages(task_id,role,content,status,created_at) VALUES(?,?,?,?,?)",
                (task_id, "user", content, "pending", now),
            )
            message_id = cur.lastrowid
            con.execute("UPDATE tasks SET updated_at=? WHERE id=?", (now, task_id))
        self.event(task_id, "conversation.message_received", {
            "message_id": message_id, "content": content, "chars": len(content),
        })
        return {"id": message_id, "task_id": task_id, "role": "user", "content": content,
                "status": "pending", "created_at": now}

    def claim_message(self) -> dict | None:
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT * FROM messages WHERE status='pending' ORDER BY id LIMIT 1").fetchone()
            if not row:
                con.commit()
                return None
            con.execute("UPDATE messages SET status='processing' WHERE id=?", (row["id"],))
            con.commit()
        return dict(row)

    def complete_message(self, message_id: int, task_id: str, answer: str):
        now = utc_now()
        with self.connect() as con:
            con.execute("UPDATE messages SET status='complete' WHERE id=?", (message_id,))
            con.execute("INSERT INTO messages(task_id,role,content,status,created_at) VALUES(?,?,?,?,?)",
                        (task_id, "assistant", answer, "complete", now))
            con.execute("UPDATE tasks SET updated_at=? WHERE id=?", (now, task_id))
        self.event(task_id, "assistant.reply", {"message_id": message_id, "answer": answer, "chars": len(answer)})

    def fail_message(self, message_id: int, task_id: str, error: str):
        with self.connect() as con:
            con.execute("UPDATE messages SET status='failed' WHERE id=?", (message_id,))
        self.event(task_id, "conversation.reply_failed", {"message_id": message_id, "error": error[:1000]}, "error")

    def add_assistant_message(self, task_id: str, content: str):
        now = utc_now()
        with self.connect() as con:
            con.execute(
                "INSERT INTO messages(task_id,role,content,status,created_at) VALUES(?,?,?,?,?)",
                (task_id, "assistant", content, "complete", now),
            )
            con.execute("UPDATE tasks SET updated_at=? WHERE id=?", (now, task_id))
        self.event(task_id, "assistant.reply", {"answer": content, "chars": len(content)})

    def messages(self, task_id: str) -> list[dict]:
        with self.connect() as con:
            rows = con.execute("SELECT * FROM messages WHERE task_id=? ORDER BY id LIMIT 250",
                               (task_id,)).fetchall()
        return [dict(row) for row in rows]

    def events(self, task_id: str | None = None, after_id: int = 0) -> list[dict]:
        with self.connect() as con:
            if task_id:
                rows = con.execute(
                    "SELECT * FROM events WHERE task_id=? AND id>? ORDER BY id DESC LIMIT 200",
                    (task_id, after_id),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM events WHERE id>? ORDER BY id DESC LIMIT 200", (after_id,)
                ).fetchall()
        result = []
        for row in reversed(rows):
            item = dict(row)
            item["details"] = json.loads(item.pop("details_json"))
            result.append(item)
        return result

    def counts(self) -> dict:
        with self.connect() as con:
            rows = con.execute("SELECT status,COUNT(*) AS count FROM tasks GROUP BY status").fetchall()
        return {row["status"]: row["count"] for row in rows}


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: int = 240):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _chat(self, messages: list[dict], *, json_mode: bool = False) -> tuple[str, dict]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": 1800},
        }
        if json_mode:
            payload["format"] = "json"
        request = urllib.request.Request(
            self.base_url + "/api/chat",
            data=json_bytes(payload),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read(2 * 1024 * 1024 + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError("local Ollama request failed: %s" % str(exc)[:240]) from exc
        if len(raw) > 2 * 1024 * 1024:
            raise RuntimeError("local model response exceeded size limit")
        try:
            data = json.loads(raw.decode("utf-8"))
            message = data["message"]["content"]
        except (UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError("local model returned an invalid response") from exc
        if not isinstance(message, str) or not message.strip():
            raise RuntimeError("local model returned an empty response")
        metrics = {
            "model": self.model,
            "provider": "Ollama (local CPU)",
            "elapsed_ms": round((time.monotonic() - started) * 1000),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "eval_count": data.get("eval_count"),
            "done_reason": data.get("done_reason"),
            "response_chars": len(message),
        }
        return message.strip(), metrics

    def plan(self, prompt: str) -> tuple[dict, dict]:
        messages = [
            {"role": "system", "content": SYSTEM_PLAN},
            {"role": "user", "content": prompt},
        ]
        raw, metrics = self._chat(messages, json_mode=True)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("model output was not valid JSON: %s" % raw[:500]) from exc
        if not isinstance(value, dict):
            raise RuntimeError("model plan must be a JSON object")
        plan = validate_plan(value)
        metrics["raw_model_output"] = raw[:12000]
        return plan, metrics

    def build_files(self, prompt: str) -> tuple[list[dict], dict]:
        messages = [{"role": "system", "content": SYSTEM_BUILD},
                    {"role": "user", "content": prompt}]
        raw, metrics = self._chat(messages, json_mode=True)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("model output was not valid project JSON: " + raw[:300]) from exc
        if not isinstance(value, dict) or not isinstance(value.get("files"), list):
            raise RuntimeError("model response must contain a files array")
        metrics["raw_model_output"] = raw[:12000]
        return value["files"], metrics

    def reply(self, history: list[dict]) -> tuple[str, dict]:
        messages = [{"role": "system", "content": SYSTEM_CHAT}] + history[-20:]
        return self._chat(messages, json_mode=False)


def bounded_text(value: Any, field: str, maximum: int) -> str:
    if not isinstance(value, str):
        raise ValueError("%s must be text" % field)
    value = value.strip()
    if not value or len(value) > maximum:
        raise ValueError("%s must contain 1-%d characters" % (field, maximum))
    return value


def validate_plan(value: dict) -> dict:
    def strings(key: str, limit: int) -> list[str]:
        raw = value.get(key, [])
        if not isinstance(raw, list) or len(raw) > limit:
            raise ValueError("plan.%s must be a list of at most %d items" % (key, limit))
        return [bounded_text(x, "plan.%s item" % key, 900) for x in raw]

    summary = bounded_text(value.get("summary", ""), "plan.summary", 1800)
    subtasks = value.get("subtasks", [])
    if not isinstance(subtasks, list) or not 1 <= len(subtasks) <= 10:
        raise ValueError("plan.subtasks must contain 1-10 items")
    clean_subtasks = []
    for item in subtasks:
        if not isinstance(item, dict):
            raise ValueError("each subtask must be an object")
        title = bounded_text(item.get("title", ""), "subtask.title", 140)
        purpose = bounded_text(item.get("purpose", ""), "subtask.purpose", 700)
        steps = item.get("steps", [])
        criteria = item.get("acceptance_criteria", [])
        if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
            raise ValueError("each subtask must have 1-8 steps")
        if not isinstance(criteria, list) or not 1 <= len(criteria) <= 8:
            raise ValueError("each subtask must have 1-8 acceptance criteria")
        risk = item.get("risk", "medium")
        if risk not in ("low", "medium", "high"):
            risk = "medium"
        clean_subtasks.append({
            "title": title, "purpose": purpose,
            "steps": [bounded_text(x, "subtask.step", 500) for x in steps],
            "acceptance_criteria": [bounded_text(x, "subtask.acceptance_criteria", 500) for x in criteria],
            "risk": risk,
        })
    requests = value.get("tool_requests", [])
    if not isinstance(requests, list) or len(requests) > 3:
        raise ValueError("plan.tool_requests must be a list of at most 3 items")
    clean_requests = []
    for request in requests:
        if not isinstance(request, dict):
            raise ValueError("tool request must be an object")
        name = bounded_text(request.get("name", ""), "tool.name", 80)
        arguments = request.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be an object")
        reason = bounded_text(request.get("reason", "Read-only context lookup"), "tool.reason", 500)
        if name not in SAFE_AUTO_TOOLS:
            raise ValueError("tool request is not in the read-only allowlist: " + name)
        TOOL_REGISTRY.validate(name, arguments)
        clean_requests.append({"name": name, "arguments": arguments, "reason": reason})
    return {
        "summary": summary,
        "assumptions": strings("assumptions", 10),
        "questions": strings("questions", 10),
        "subtasks": clean_subtasks,
        "acceptance_criteria": strings("acceptance_criteria", 12),
        "risks": strings("risks", 12),
        "tool_requests": clean_requests,
        "tool_results": [],
    }


class AgentService:
    def __init__(self, store: AssistantStore, model: OllamaClient):
        self.store = store
        self.model = model
        self.tools = PublicApiExecutor()
        self.workspace = ProjectWorkspace(str(Path(store.path).resolve().parent / "workspace"))
        self.build_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="matrixflow-assistant-agent", daemon=True)

    def build_project(self, task_id: str, prompt: str) -> bool:
        if not self.build_lock.acquire(blocking=False):
            return False
        worker = threading.Thread(target=self._process_build, args=(task_id, prompt),
                                  name="matrixflow-project-build", daemon=True)
        worker.start()
        return True

    def _process_build(self, task_id: str, prompt: str):
        self.store.event(task_id, "workspace.build_started", {
            "prompt": prompt, "model": self.model.model,
            "policy": "static HTML/CSS/JS only; no shell, network, or GitHub writes",
        })
        try:
            self.store.event(task_id, "model.request", {
                "purpose": "generate static project files", "model": self.model.model,
                "system_prompt": SYSTEM_BUILD, "prompt": prompt,
            })
            files, metrics = self.model.build_files(prompt)
            self.store.event(task_id, "model.response", metrics)
            written = self.workspace.write_files(task_id, files)
            self.store.event(task_id, "workspace.files_written", {
                "files": written, "count": len(written),
                "preview": "/preview/" + task_id + "/index.html",
            })
            self.store.add_assistant_message(
                task_id, "Project files generated: " + ", ".join(x["path"] for x in written)
                + ". Open the Live Preview panel to inspect the result. This builder writes only "
                "bounded static files; it does not run shell commands or access external networks."
            )
        except Exception as exc:
            self.store.event(task_id, "workspace.build_failed", {
                "error": "%s: %s" % (type(exc).__name__, str(exc)[:1000])
            }, "error")
            self.store.add_assistant_message(task_id, "Project build failed: " + str(exc)[:800]
                                              + ". The error is recorded in the execution trace.")
        finally:
            self.build_lock.release()

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def _loop(self):
        self.store.event(None, "agent.runtime_started", {
            "model": self.model.model,
            "provider": "Ollama local CPU",
            "capabilities": sorted(SAFE_AUTO_TOOLS),
            "execution_boundary": "planning + read-only public tools + conversation",
        })
        while not self.stop_event.is_set():
            try:
                task = self.store.claim_task()
                if task:
                    self._process_task(task)
                    continue
                message = self.store.claim_message()
                if message:
                    self._process_message(message)
                    continue
            except Exception as exc:
                self.store.event(None, "agent.loop_error", {
                    "error": "%s: %s" % (type(exc).__name__, str(exc)[:400])
                }, "error")
            self.stop_event.wait(0.5)
        self.store.event(None, "agent.runtime_stopped", {"model": self.model.model}, "warning")

    def _process_task(self, task: dict):
        task_id = task["id"]
        prompt = task["prompt"]
        self.store.event(task_id, "model.request", {
            "purpose": "task decomposition",
            "model": self.model.model,
            "provider": "Ollama local CPU",
            "prompt_chars": len(prompt),
            "prompt": prompt,
            "system_prompt": SYSTEM_PLAN,
            "response_format": "JSON",
            "execution_boundary": "no shell, project writes, or GitHub writes",
        })
        try:
            plan, metrics = self.model.plan(prompt)
            self.store.event(task_id, "model.response", metrics)
            results = []
            for index, request in enumerate(plan["tool_requests"]):
                name = request["name"]
                args = request["arguments"]
                if not task.get("allow_public_tools", 0):
                    result = {
                        "name": name, "status": "skipped_permission",
                        "reason": "Public read tools were not enabled for this task.",
                    }
                    results.append(result)
                    self.store.event(task_id, "tool.skipped", {
                        "name": name, "arguments": args,
                        "reason": "The owner did not opt this task into external public services.",
                    }, "warning")
                    continue
                self.store.event(task_id, "tool.started", {
                    "index": index, "name": name, "arguments": args, "reason": request["reason"],
                    "policy": "read-only allowlist",
                })
                started = time.monotonic()
                try:
                    tool_task = TaskRequest(
                        task_id="assistant-" + uuid.uuid4().hex,
                        capability=name,
                        payload=args,
                        permissions=(name,),
                        timeout_seconds=25,
                    )
                    output = self.tools.execute(tool_task)
                    result = {
                        "name": name, "status": "success",
                        "elapsed_ms": round((time.monotonic() - started) * 1000),
                        "output": output,
                    }
                    self.store.event(task_id, "tool.completed", {
                        "name": name, "elapsed_ms": result["elapsed_ms"], "output": output,
                    })
                except Exception as exc:
                    result = {"name": name, "status": "failed", "error": str(exc)[:1000]}
                    self.store.event(task_id, "tool.failed", {
                        "name": name, "error": str(exc)[:1000],
                    }, "warning")
                results.append(result)
            plan["tool_results"] = results
            self.store.finish_plan(task_id, plan)
            self.store.add_assistant_message(
                task_id,
                "I've analysed the request and prepared a task breakdown. "
                + plan["summary"]
                + "\nReview the subtasks, assumptions, questions, evidence and risks in the dashboard. "
                + "Nothing has been executed or changed.",
            )
        except Exception as exc:
            self.store.fail_task(task_id, "%s: %s" % (type(exc).__name__, str(exc)))
            self.store.event(task_id, "model.error", {
                "model": self.model.model, "error": "%s: %s" % (type(exc).__name__, str(exc)[:1000])
            }, "error")

    def _process_message(self, message: dict):
        task_id = message["task_id"]
        try:
            history = self.store.messages(task_id)
            prompt_history = [
                {"role": item["role"], "content": item["content"]}
                for item in history if item["status"] in ("complete", "processing")
                and item["role"] in ("user", "assistant")
            ]
            self.store.event(task_id, "model.request", {
                "purpose": "follow-up conversation",
                "model": self.model.model,
                "provider": "Ollama local CPU",
                "prompt_chars": len(message["content"]),
                "prompt": message["content"],
                "system_prompt": SYSTEM_CHAT,
                "conversation_context": prompt_history,
            })
            answer, metrics = self.model.reply(prompt_history)
            self.store.event(task_id, "model.response", metrics)
            self.store.complete_message(message["id"], task_id, answer)
        except Exception as exc:
            self.store.fail_message(message["id"], task_id, "%s: %s" % (type(exc).__name__, str(exc)))
            self.store.event(task_id, "model.error", {
                "model": self.model.model, "error": "%s: %s" % (type(exc).__name__, str(exc)[:1000])
            }, "error")


def read_linux_memory() -> dict:
    data = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            parts = value.strip().split()
            if parts and parts[0].isdigit():
                data[key] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1] == "kB" else 1)
    except (OSError, ValueError):
        pass
    return {
        "total_bytes": data.get("MemTotal"),
        "available_bytes": data.get("MemAvailable"),
        "used_bytes": (data.get("MemTotal", 0) - data.get("MemAvailable", 0)) if data else None,
    }


def resource_snapshot(started_at: float, model: OllamaClient, store: AssistantStore) -> dict:
    usage = shutil.disk_usage(ROOT)
    try:
        load = list(os.getloadavg())
    except (AttributeError, OSError):
        load = None
    rss = None
    try:
        status = Path("/proc/self/status").read_text()
        match = re.search(r"^VmRSS:\s+(\d+)\s+kB", status, re.M)
        rss = int(match.group(1)) * 1024 if match else None
    except OSError:
        pass
    model_reachable = False
    try:
        req = urllib.request.Request(model.base_url + "/api/tags", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=1.5) as response:
            model_reachable = response.status == 200
    except Exception:
        pass
    return {
        "generated_at": utc_now(),
        "runner": {
            "hostname": platform.node(),
            "os": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "load_average_1_5_15": load,
            "process_rss_bytes": rss,
            "uptime_seconds": round(time.monotonic() - started_at),
            "memory": read_linux_memory(),
            "disk": {"total_bytes": usage.total, "free_bytes": usage.free, "used_bytes": usage.used},
        },
        "model": {
            "provider": "Ollama (local CPU)",
            "name": model.model,
            "endpoint": "http://127.0.0.1:11434",
            "reachable": model_reachable,
            "gpu_policy": "CPU-only runner; CUDA/ROCm visibility disabled",
        },
        "tasks": store.counts(),
    }


def make_handler(
    store: AssistantStore,
    model: OllamaClient,
    token: str,
    started_at: float,
    agent: AgentService | None = None,
    public_mode: bool = False,
    worker_pool: WorkerPool | None = None,
    worker_token: str = "",
    github_run_id: str = "",
    github_repository: str = "",
    github_token_validator=None,
):
    token_validator = github_token_validator or validate_github_worker_token
    rate_lock = threading.Lock()
    rate_buckets = defaultdict(deque)

    def client_ip(handler) -> str:
        # The origin listens on loopback and is reachable only through cloudflared.
        candidate = handler.headers.get("CF-Connecting-IP", "")
        try:
            return str(ipaddress.ip_address(candidate))
        except ValueError:
            return str(handler.client_address[0])

    def rate_allowed(handler, scope: str, limit: int, window_seconds: int) -> bool:
        now = time.monotonic()
        key = (client_ip(handler), scope)
        with rate_lock:
            bucket = rate_buckets[key]
            while bucket and now - bucket[0] > window_seconds:
                bucket.popleft()
            if len(bucket) >= limit:
                return False
            bucket.append(now)
            if len(rate_buckets) > 5000:
                for old_key in list(rate_buckets.keys()):
                    old_bucket = rate_buckets[old_key]
                    while old_bucket and now - old_bucket[0] > 3600:
                        old_bucket.popleft()
                    if not old_bucket:
                        rate_buckets.pop(old_key, None)
            return True

    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowProjectAssistant/0.1"

        def _send(self, status: int, value: Any, content_type: str = "application/json; charset=utf-8"):
            raw = value if isinstance(value, bytes) else json_bytes(value)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                "connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(raw)

        def _error(self, status: int, message: str):
            self._send(status, {"error": message})

        def _authorized(self) -> bool:
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin:
                try:
                    if urlsplit(origin).netloc.lower() != host.lower():
                        self._error(403, "Cross-origin request rejected.")
                        return False
                except ValueError:
                    self._error(403, "Invalid request origin.")
                    return False

            if public_mode:
                scope = "read" if self.command == "GET" else "write"
                limit = 180 if scope == "read" else 30
                if not rate_allowed(self, scope, limit, 60):
                    self._error(429, "Temporary public-session rate limit reached. Try again shortly.")
                    return False
                return True

            if not token:
                self._error(503, "Dashboard access is not configured.")
                return False
            auth = self.headers.get("Authorization", "")
            supplied = auth[7:] if auth.startswith("Bearer ") else ""
            if not secrets.compare_digest(supplied.encode(), token.encode()):
                self._error(401, "Authentication required.")
                return False
            return True

        def _worker_authorized(self) -> bool:
            auth = self.headers.get("Authorization", "")
            supplied = auth[7:] if auth.startswith("Bearer ") else ""
            if worker_token and len(worker_token) >= 32:
                if not secrets.compare_digest(supplied.encode(), worker_token.encode()):
                    self._error(401, "Worker authentication failed.")
                    return False
                self.worker_identity = None
                return True
            identity = worker_pool.authenticate_token(supplied) if worker_pool and supplied else None
            if not identity:
                self._error(401, "Worker authentication failed.")
                return False
            self.worker_identity = identity
            return True

        def _body(self) -> dict:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("request body must be between 1 and %d bytes" % MAX_BODY_BYTES)
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("body must be valid JSON") from exc
            if not isinstance(data, dict):
                raise ValueError("body must be a JSON object")
            return data

        def do_GET(self):
            path_only = self.path.split("?", 1)[0]
            if path_only == "/api/v1/worker/claim":
                if not self._worker_authorized():
                    return
                if worker_pool is None:
                    self._error(503, "Worker pool is not configured.")
                    return
                worker_id = parse_qs(urlsplit(self.path).query).get("worker_id", [""])[0]
                try:
                    if getattr(self,"worker_identity",None) and worker_id != self.worker_identity:
                        self._error(403, "Worker identity does not match this session.")
                        return
                    job = worker_pool.claim(worker_id)
                    self._send(200, {"job": job})
                except ValueError as exc:
                    self._error(400, str(exc))
                return
            if self.path.startswith("/preview/"):
                if not public_mode and not self._authorized():
                    return
                parts = self.path.split("?", 1)[0].strip("/").split("/")
                if len(parts) < 2 or len(parts) > 10:
                    self._error(404, "Preview not found.")
                    return
                task_id = parts[1]
                relative = "/".join(parts[2:]) if len(parts) > 2 else "index.html"
                try:
                    preview = ProjectWorkspace(str(Path(store.path).resolve().parent / "workspace"))
                    raw, mime = preview.read_preview(task_id, relative)
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header("Content-Security-Policy",
                        "sandbox allow-scripts; default-src 'self' data: blob:; "
                        "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                        "connect-src 'none'; img-src 'self' data: blob:; object-src 'none'; "
                        "base-uri 'none'; form-action 'none'; frame-ancestors 'self'")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                except (WorkspaceError, FileNotFoundError, OSError):
                    self._error(404, "Preview file not found.")
                    return
            if self.path in ("/", "/index.html"):
                try:
                    page = INDEX.read_bytes()
                except OSError:
                    self._error(503, "Dashboard page is missing.")
                    return
                self._send(200, page, "text/html; charset=utf-8")
                return
            if self.path == "/api/v1/health":
                self._send(200, {"ok": True, "service": "matrixflow-project-assistant",
                                 "authenticated_controls": bool(token) and not public_mode,
                                 "public_access": bool(public_mode),
                                 "worker_pool_enabled": bool(worker_pool and worker_token)})
                return
            if not self._authorized():
                return
            if self.path == "/api/v1/status":
                self._send(200, resource_snapshot(started_at, model, store))
                return
            if self.path == "/api/v1/agents":
                self._send(200, {"agents": worker_pool.list_workers() if worker_pool else [],
                                 "worker_pool_enabled": bool(worker_pool and worker_token)})
                return
            if path_only.startswith("/api/v1/agents/jobs/"):
                job_id = path_only.rsplit("/", 1)[-1]
                if not re.fullmatch(r"[a-f0-9]{32}", job_id):
                    self._error(404, "Agent job not found.")
                    return
                after = parse_qs(urlsplit(self.path).query).get("after", ["0"])[0]
                try:
                    snapshot = worker_pool.get_job(job_id, int(after)) if worker_pool else None
                except ValueError:
                    self._error(400, "Invalid chunk cursor.")
                    return
                if not snapshot:
                    self._error(404, "Agent job not found.")
                    return
                self._send(200, {"job": snapshot})
                return
            if self.path == "/api/v1/tasks":
                self._send(200, {"tasks": store.list_tasks()})
                return
            if self.path.startswith("/api/v1/tasks/"):
                task_id = unquote(self.path[len("/api/v1/tasks/"):].split("?", 1)[0])
                if "/" in task_id or not re.fullmatch(r"[a-f0-9]{32}", task_id):
                    self._error(404, "Task not found.")
                    return
                task = store.get_task(task_id)
                if not task:
                    self._error(404, "Task not found.")
                    return
                workspace = ProjectWorkspace(str(Path(store.path).resolve().parent / "workspace"))
                self._send(200, {"task": task, "messages": store.messages(task_id),
                                "events": store.events(task_id), "files": workspace.list_files(task_id),
                                "preview_url": "/preview/" + task_id + "/index.html"})
                return
            if self.path == "/api/v1/events":
                self._send(200, {"events": store.events()})
                return
            self._error(404, "Not found.")

        def do_POST(self):
            worker_route = self.path.split("?", 1)[0].startswith("/api/v1/worker/")
            worker_enroll = self.path.split("?", 1)[0] == "/api/v1/worker/enroll"
            if not (worker_enroll or (self._worker_authorized() if worker_route else self._authorized())):
                return
            try:
                data = self._body()
                if worker_route:
                    if worker_pool is None:
                        self._error(503, "Worker pool is not configured.")
                        return
                    if self.path == "/api/v1/worker/enroll":
                        valid = token_validator(
                            data.get("github_token"), data.get("repository"), data.get("run_id"),
                            github_repository, github_run_id, data.get("worker_id"))
                        if not valid:
                            self._error(401, "GitHub Actions worker identity could not be validated.")
                            return
                        result = worker_pool.register(data.get("worker_id"), data.get("role"), data.get("model"))
                        self._send(201, {"agent": result})
                        return
                    if getattr(self,"worker_identity",None) and data.get("worker_id") != self.worker_identity:
                        self._error(403, "Worker identity does not match this session.")
                        return
                    if self.path == "/api/v1/worker/register":
                        result = worker_pool.register(data.get("worker_id"), data.get("role"), data.get("model"))
                        self._send(201, {"agent": result})
                        return
                    if self.path == "/api/v1/worker/heartbeat":
                        ok = worker_pool.heartbeat(data.get("worker_id"), data.get("job_id"))
                        if not ok:
                            self._error(409, "Worker or job lease was not found.")
                        else:
                            self._send(200, {"status": "ok"})
                        return
                    if self.path == "/api/v1/worker/chunk":
                        result = worker_pool.append_chunk(data.get("worker_id"), data.get("job_id"), data.get("content"))
                        self._send(200, result)
                        return
                    if self.path == "/api/v1/worker/complete":
                        result = worker_pool.complete(data.get("worker_id"), data.get("job_id"), data.get("error"), data.get("metrics"))
                        self._send(200, result)
                        return
                    self._error(404, "Unknown worker endpoint.")
                    return
                if self.path == "/api/v1/agents/jobs":
                    if worker_pool is None or not worker_token:
                        self._error(503, "Remote worker pool is not enabled.")
                        return
                    if public_mode and not rate_allowed(self, "agent-job", 20, 60):
                        self._error(429, "Agent terminal rate limit reached.")
                        return
                    prompt = bounded_text(data.get("prompt"), "prompt", 6000)
                    worker_id = data.get("worker_id") or None
                    result = worker_pool.create_job(prompt, worker_id)
                    self._send(202, {"job": result})
                    return
                if self.path == "/api/v1/tasks":
                    if public_mode:
                        if not rate_allowed(self, "create-task", 4, 600):
                            self._error(429, "Public session limit: at most four new tasks per IP every ten minutes.")
                            return
                        counts = store.counts()
                        if counts.get("queued", 0) + counts.get("planning", 0) >= 3:
                            self._error(429, "The assistant task queue is full. Wait for an active task to finish.")
                            return
                    prompt = bounded_text(data.get("prompt"), "prompt", MAX_TASK_TEXT)
                    allow_public_tools = data.get("allow_public_tools", False)
                    if not isinstance(allow_public_tools, bool):
                        raise ValueError("allow_public_tools must be a boolean")
                    task = store.create_task(prompt, allow_public_tools=allow_public_tools)
                    self._send(201, {"task": task})
                    return
                parts = self.path.strip("/").split("/")
                if len(parts) < 4 or parts[0:3] != ["api", "v1", "tasks"]:
                    self._error(404, "Not found.")
                    return
                task_id = unquote(parts[3])
                if not re.fullmatch(r"[a-f0-9]{32}", task_id):
                    self._error(404, "Task not found.")
                    return
                if parts[4:] == ["build"]:
                    prompt = bounded_text(data.get("prompt"), "build prompt", 4000)
                    if public_mode and not rate_allowed(self, "project-build", 3, 600):
                        self._error(429, "Public session limit: at most three builds per IP every ten minutes.")
                        return
                    if not store.get_task(task_id):
                        self._error(404, "Task not found.")
                        return
                    if agent is None:
                        self._error(503, "Project builder is not configured.")
                        return
                    store.event(task_id, "workspace.build_requested", {"prompt": prompt})
                    if not agent.build_project(task_id, prompt):
                        self._error(429, "A project build is already running. Wait for it to finish.")
                        return
                    self._send(202, {"status": "building", "task_id": task_id})
                    return
                if parts[4:] == ["messages"]:
                    if public_mode and not rate_allowed(self, "chat-message", 20, 60):
                        self._error(429, "Public session limit: too many chat messages. Try again shortly.")
                        return
                    content = bounded_text(data.get("content"), "content", MAX_CHAT_TEXT)
                    message = store.add_message(task_id, content)
                    if message is None:
                        self._error(404, "Task not found.")
                    else:
                        self._send(202, {"message": message})
                    return
                if parts[4:] == ["approve"]:
                    if not store.approve_task(task_id):
                        self._error(409, "Task is not waiting for plan approval.")
                    else:
                        self._send(200, {"status": "approved", "execution_enabled": False})
                    return
                if parts[4:] == ["cancel"]:
                    if not store.cancel_task(task_id):
                        self._error(409, "Task cannot be cancelled in its current state.")
                    else:
                        self._send(200, {"status": "cancelled"})
                    return
                self._error(404, "Not found.")
            except ValueError as exc:
                self._error(400, str(exc))
            except Exception as exc:
                self._error(500, "%s: %s" % (type(exc).__name__, str(exc)[:240]))

        def do_OPTIONS(self):
            self._error(405, "OPTIONS is not supported; use same-origin requests.")

        def log_message(self, fmt, *args):
            print("ASSISTANT_HTTP " + (fmt % args), flush=True)

    return Handler


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MatrixFlow authenticated project assistant")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--database", default=os.environ.get("MATRIXFLOW_ASSISTANT_DB", "matrixflow-assistant.sqlite3"))
    parser.add_argument("--model-url", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    parser.add_argument("--model", default=os.environ.get("MATRIXFLOW_MODEL", "qwen2.5-coder:3b"))
    args = parser.parse_args(argv)

    token = os.environ.get("MATRIXFLOW_ASSISTANT_TOKEN", "")
    store = AssistantStore(args.database)
    model = OllamaClient(args.model_url, args.model)
    started_at = time.monotonic()
    agent = AgentService(store, model)
    public_mode = os.environ.get("MATRIXFLOW_ASSISTANT_PUBLIC_MODE") == "1"
    worker_token = os.environ.get("MATRIXFLOW_WORKER_TOKEN", "")
    github_run_id = os.environ.get("MATRIXFLOW_GITHUB_RUN_ID", "")
    github_repository = os.environ.get("MATRIXFLOW_GITHUB_REPOSITORY", "")
    worker_pool = WorkerPool(args.database)
    httpd = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(store, model, token, started_at, agent, public_mode=public_mode,
                     worker_pool=worker_pool, worker_token=worker_token,
                     github_run_id=github_run_id, github_repository=github_repository),
    )
    httpd.daemon_threads = True
    agent.start()
    store.event(None, "dashboard.started", {
        "host": args.host, "port": args.port, "model": args.model,
        "token_configured": bool(token), "database": str(Path(args.database).resolve()),
        "execution_mode": "planning-only",
        "worker_pool_enabled": bool(worker_token and len(worker_token) >= 32),
    })
    print("MATRIXFLOW_ASSISTANT_READY " + json.dumps({
        "port": args.port, "model": args.model, "token_configured": bool(token),
        "public_mode": public_mode, "execution_mode": "planning-only", "cpu_only": True,
    }), flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        agent.stop()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
