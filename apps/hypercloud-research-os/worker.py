#!/usr/bin/env python3
"""CPU-only Ollama worker for HyperCloud Research OS.

The worker asks a local Ollama model to produce a research response. It does
not run model-generated shell commands or modify repositories.
"""
import json
import os
import platform
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid

CONTROL_URL = os.getenv("HYPERCLOUD_URL", "https://research-os-production.up.railway.app").rstrip("/")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")
WORKER_VERSION = "0.2.1"
WORKER_ID = os.getenv("WORKER_ID", socket.gethostname() + "-" + uuid.uuid4().hex[:8])
WORKER_NAME = os.getenv("WORKER_NAME", WORKER_ID)
WORKER_TOKEN = os.getenv("WORKER_TOKEN", "")
POLL_SECONDS = float(os.getenv("POLL_SECONDS", "5"))
HEARTBEAT_SECONDS = float(os.getenv("HEARTBEAT_SECONDS", "25"))
HTTP_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "1200"))
MAX_TASKS = int(os.getenv("MAX_TASKS", "0"))
IDLE_EXIT_SECONDS = int(os.getenv("IDLE_EXIT_SECONDS", "0"))


def request_json(url, method="GET", payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if WORKER_TOKEN:
        headers["X-Worker-Token"] = WORKER_TOKEN
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def register():
    return request_json(CONTROL_URL + "/api/workers/register", "POST", {
        "id": WORKER_ID,
        "name": WORKER_NAME,
        "architecture": platform.machine() + "/" + platform.system(),
        "capabilities": ["cpu", "ollama", "research", "no-shell-execution"],
    })


def heartbeat_loop(stop_event):
    while not stop_event.wait(HEARTBEAT_SECONDS):
        try:
            request_json(CONTROL_URL + "/api/workers/" + WORKER_ID + "/heartbeat", "POST", {})
        except Exception as exc:
            print("heartbeat warning:", repr(exc), flush=True)


def run_model(task):
    prompt = (
        "You are a research worker in HyperCloud Research OS. Work only on the "
        "task described below. Be precise, distinguish verified facts from "
        "hypotheses, state limitations, and provide a concise result with "
        "evidence or reproducible next steps. You cannot claim to have changed "
        "files, run tests, accessed external systems, or verified results unless "
        "those actions were actually performed. This worker does not provide "
        "shell or repository tools.\n\n"
        "TASK TITLE: " + task["title"] + "\n"
        "ROLE: " + task.get("role", "researcher") + "\n"
        "OBJECTIVE:\n" + task["objective"] + "\n"
    )
    result = request_json(OLLAMA_URL + "/api/chat", "POST", {
        "model": MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"num_gpu": 0, "temperature": 0.2},
    }, timeout=HTTP_TIMEOUT)
    message = result.get("message", {}).get("content", "").strip()
    if not message:
        raise RuntimeError("Ollama returned no message content: " + json.dumps(result)[:1000])
    return "Model: " + MODEL + " (CPU-only request; num_gpu=0)\n\n" + message


def process(task):
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat_loop, args=(stop,), daemon=True)
    thread.start()
    try:
        result = run_model(task)
        success = True
    except Exception as exc:
        result = "Worker execution failed: " + repr(exc)
        success = False
    finally:
        stop.set()
        thread.join(timeout=2)
    response = request_json(CONTROL_URL + "/api/tasks/" + task["id"] + "/complete",
                            "POST", {"worker_id": WORKER_ID, "result": result, "success": success})
    print("task", task["id"], "=>", response.get("status"), flush=True)


def main():
    print("HyperCloud CPU worker", WORKER_VERSION, WORKER_ID, "model", MODEL, "control", CONTROL_URL, flush=True)
    register()
    print("registered", flush=True)
    processed = 0
    idle_since = time.time()
    while True:
        try:
            request_json(CONTROL_URL + "/api/workers/" + WORKER_ID + "/heartbeat", "POST", {})
            claimed = request_json(CONTROL_URL + "/api/workers/" + WORKER_ID + "/claim", "POST", {})
            task = claimed.get("task")
            if task:
                idle_since = time.time()
                print("claimed:", task["id"], task["title"], flush=True)
                process(task)
                processed += 1
                if MAX_TASKS and processed >= MAX_TASKS:
                    print("task limit reached", processed, flush=True)
                    return
            else:
                if IDLE_EXIT_SECONDS and time.time() - idle_since >= IDLE_EXIT_SECONDS:
                    print("idle timeout reached; worker exiting", flush=True)
                    return
                time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            print("stopping", flush=True)
            return
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            print("HTTP error:", exc.code, detail, flush=True)
            time.sleep(min(POLL_SECONDS * 3, 30))
        except Exception as exc:
            print("worker loop error:", repr(exc), flush=True)
            time.sleep(min(POLL_SECONDS * 3, 30))


if __name__ == "__main__":
    main()
