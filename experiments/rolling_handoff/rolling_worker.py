#!/usr/bin/env python3
"""MatrixFlow rolling runner handoff pilot; issue #526 carries synthetic test data only. Poll conservatively to protect the Actions API quota."""
import argparse, base64, hashlib, json, os, sys, time, urllib.error, urllib.request
from datetime import datetime, timezone

API = "https://api.github.com"
ISSUE = 526
MARKER = "<!-- MFRH_NODE -->"
SESSION = "matrixflow-rolling-handoff-v1"
POLL = 30
HEARTBEAT = 120
CHECKPOINT_INTERVAL = 120
HANDOFF_WAIT = 18 * 60
TERMINAL_HOLD = 12 * 60

def utc():
    return datetime.now(timezone.utc).isoformat()

def api(method, url, token, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, method=method, headers={
        "Accept": "application/vnd.github+json", "Authorization": "Bearer " + token,
        "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json",
        "User-Agent": "MatrixFlow-Rolling-Handoff"})
    try:
        with urllib.request.urlopen(req, timeout=25) as response:
            raw = response.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:1000]
        raise RuntimeError(f"GitHub API {exc.code}: {detail}") from exc

def make_checkpoint(worker_id, run_id, sequence):
    seed = f"{SESSION}:{worker_id}:{run_id}:{sequence}".encode()
    payload = b"".join(hashlib.sha256(seed + i.to_bytes(4, "big")).digest() for i in range(128))
    return {"sequence": sequence, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "payload_b64": base64.b64encode(payload).decode()}

def verify_checkpoint(checkpoint):
    try:
        payload = base64.b64decode(checkpoint["payload_b64"], validate=True)
        return len(payload) == checkpoint["bytes"] and hashlib.sha256(payload).hexdigest() == checkpoint["sha256"]
    except Exception:
        return False

def parse_comment(body):
    if not body.startswith(MARKER + "\n"):
        return None
    try:
        return json.loads(body[len(MARKER) + 1:])
    except Exception:
        return None

class Worker:
    def __init__(self, worker_id, generation, max_generations, run_id, ref, token, repo):
        self.worker_id, self.generation = worker_id, generation
        self.max_generations, self.run_id, self.ref = max_generations, run_id, ref
        self.token, self.repo = token, repo
        self.comments_url = f"{API}/repos/{repo}/issues/{ISSUE}/comments?per_page=100&sort=updated&direction=desc"
        self.comment_id = None
        self.state = None
        self.started = time.monotonic()
        self.last_publish = 0.0
        self.last_checkpoint = 0.0
        self.parent = None

    def emit(self, event, **fields):
        print(json.dumps({"event": event, "worker": self.worker_id, "generation": self.generation,
                          "run_id": self.run_id, "utc": utc(), **fields}), flush=True)

    def all_states(self):
        comments = api("GET", self.comments_url, self.token)
        return [item for comment in comments
                if (item := parse_comment(comment.get("body", "")))
                and item.get("session") == SESSION and item.get("worker_id") == self.worker_id]

    def publish(self, status, **extra):
        doc = {"session": SESSION, "worker_id": self.worker_id, "generation": self.generation,
               "run_id": self.run_id, "status": status, "updated_utc": utc(),
               **(self.state or {}), **extra}
        body = MARKER + "\n" + json.dumps(doc, sort_keys=True, separators=(",", ":"))
        if self.comment_id is None:
            result = api("POST", f"{API}/repos/{self.repo}/issues/{ISSUE}/comments",
                         self.token, {"body": body})
            self.comment_id = result["id"]
            self.emit("registered", comment_id=self.comment_id, status=status)
        else:
            api("PATCH", f"{API}/repos/{self.repo}/issues/comments/{self.comment_id}",
                self.token, {"body": body})
        self.last_publish = time.monotonic()
        return doc

    def load_predecessor(self):
        candidates = [s for s in self.all_states()
                      if int(s.get("generation", -1)) < self.generation
                      and s.get("status") in ("active", "draining")]
        return max(candidates, key=lambda s: int(s.get("generation", -1))) if candidates else None

    def requests_for_me(self):
        return [s for s in self.all_states() if s.get("status") == "request"
                and s.get("parent_run_id") == self.run_id
                and int(s.get("generation", -1)) > self.generation]

    def find_run_state(self, run_id):
        return next((s for s in self.all_states() if s.get("run_id") == run_id), None)

    def request_successor(self):
        if self.worker_id != "ubuntu-x64":
            return
        if self.max_generations and self.generation + 1 >= self.max_generations:
            self.emit("terminal_generation", max_generations=self.max_generations)
            return
        url = f"{API}/repos/{self.repo}/actions/workflows/matrixflow-runner-rolling-handoff.yml/dispatches"
        api("POST", url, self.token, {"ref": self.ref, "inputs": {
            "generation": str(self.generation + 1), "max_generations": str(self.max_generations)}})
        self.emit("successor_workflow_dispatched", next_generation=self.generation + 1)
        self.dispatch_time = time.monotonic()

    def new_generation(self):
        predecessor = None
        deadline = time.monotonic() + 120
        while predecessor is None and time.monotonic() < deadline:
            predecessor = self.load_predecessor()
            if predecessor is None:
                time.sleep(POLL)
        if predecessor is None:
            self.emit("predecessor_missing", expected_generation=self.generation - 1)
            return False
        self.parent = predecessor["run_id"]
        self.publish("request", parent_run_id=self.parent)
        self.emit("handoff_requested", parent_run_id=self.parent)
        deadline = time.monotonic() + HANDOFF_WAIT
        while time.monotonic() < deadline:
            parent = self.find_run_state(self.parent)
            if parent and parent.get("status") == "draining":
                checkpoint = {k: parent.get(k) for k in ("sequence", "bytes", "sha256", "payload_b64")}
                if not verify_checkpoint(checkpoint):
                    self.emit("checkpoint_invalid", parent_run_id=self.parent)
                    return False
                self.state = checkpoint
                self.publish("ready", parent_run_id=self.parent,
                             accepted_checkpoint_sha256=checkpoint["sha256"])
                self.emit("replacement_verified", parent_run_id=self.parent,
                          sequence=checkpoint["sequence"], bytes=checkpoint["bytes"],
                          sha256=checkpoint["sha256"])
                break
            time.sleep(POLL)
        else:
            self.emit("handoff_timeout_waiting_for_drain", parent_run_id=self.parent)
            return False
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            parent = self.find_run_state(self.parent)
            if parent and parent.get("status") == "retired":
                self.emit("predecessor_retired", parent_run_id=self.parent)
                self.state = make_checkpoint(self.worker_id, self.run_id,
                                             int(checkpoint["sequence"]) + 1)
                self.publish("active", parent_run_id=self.parent,
                             inherited_checkpoint_sha256=checkpoint["sha256"])
                self.last_checkpoint = time.monotonic()
                return True
            time.sleep(POLL)
        self.emit("predecessor_did_not_ack_retirement", parent_run_id=self.parent)
        return False

    def run(self):
        if self.generation == 0:
            self.state = make_checkpoint(self.worker_id, self.run_id, 0)
            self.publish("active")
        elif not self.new_generation():
            return 2

        terminal = bool(self.max_generations and self.generation + 1 >= self.max_generations)
        next_dispatch_at = self.started + 10 * 60
        terminal_deadline = self.started + TERMINAL_HOLD
        dispatched = False
        while True:
            now = time.monotonic()
            if terminal and now >= terminal_deadline:
                self.publish("complete")
                self.emit("terminal_generation_complete", uptime_seconds=int(now - self.started))
                return 0

            if not terminal and self.worker_id == "ubuntu-x64" and not dispatched and now >= next_dispatch_at:
                try:
                    self.request_successor()
                    dispatched = True
                except Exception as exc:
                    self.emit("successor_dispatch_failed", error=str(exc))
                    return 3

            requests = self.requests_for_me()
            if requests and self.state:
                request = max(requests, key=lambda s: int(s.get("generation", -1)))
                checkpoint = dict(self.state)
                if not verify_checkpoint(checkpoint):
                    self.emit("local_checkpoint_invalid")
                    return 4
                self.publish("draining", successor_run_id=request["run_id"],
                             successor_generation=request["generation"])
                self.emit("draining_for_successor", successor_run_id=request["run_id"],
                          checkpoint_sha256=checkpoint["sha256"])
                ack_deadline = time.monotonic() + HANDOFF_WAIT
                while time.monotonic() < ack_deadline:
                    successor_state = self.find_run_state(request["run_id"])
                    if (successor_state and successor_state.get("status") == "ready"
                            and successor_state.get("parent_run_id") == self.run_id
                            and successor_state.get("accepted_checkpoint_sha256") == checkpoint["sha256"]):
                        self.publish("retired", successor_run_id=request["run_id"],
                                     final_checkpoint_sha256=checkpoint["sha256"])
                        self.emit("handoff_complete", successor_run_id=request["run_id"],
                                  checkpoint_sha256=checkpoint["sha256"])
                        return 0
                    time.sleep(POLL)
                self.emit("handoff_ack_timeout", successor_run_id=request["run_id"])
                return 5

            if now - self.last_checkpoint >= CHECKPOINT_INTERVAL:
                self.state = make_checkpoint(self.worker_id, self.run_id,
                                             int(self.state.get("sequence", 0)) + 1)
                self.last_checkpoint = now
            if now - self.last_publish >= HEARTBEAT:
                self.publish("active")
            if not terminal and now - self.started > 29 * 60:
                self.publish("handoff_timeout")
                self.emit("handoff_timeout_no_successor")
                return 6
            time.sleep(POLL)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--max-generations", type=int, default=3,
                        help="0 means continue rolling indefinitely")
    args = parser.parse_args()
    required = ["GITHUB_TOKEN", "GITHUB_REPOSITORY", "GITHUB_RUN_ID", "GITHUB_REF_NAME"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        print("Missing environment: " + ", ".join(missing), file=sys.stderr)
        return 10
    worker = Worker(args.worker_id, args.generation, args.max_generations,
                    os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_REF_NAME"],
                    os.environ["GITHUB_TOKEN"], os.environ["GITHUB_REPOSITORY"])
    try:
        return worker.run()
    except Exception as exc:
        worker.emit("fatal", error=str(exc))
        raise

if __name__ == "__main__":
    raise SystemExit(main())
