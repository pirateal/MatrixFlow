#!/usr/bin/env python3
"""Supervise Cloudflare Quick Tunnel for the MatrixFlow OpenAI-compatible API.

A generated trycloudflare hostname is not considered ready until real public
HTTPS requests reach the local API through Cloudflare and return a healthy
gateway plus the expected model catalogue. Failed public ingress is restarted
with bounded retries; each replacement URL is atomically published.
"""
import argparse
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen

URL_RE = re.compile(r"https://([A-Za-z0-9.-]+\.trycloudflare\.com)")


def endpoint_from_line(line):
    if not isinstance(line, str):
        return None
    match = URL_RE.search(line)
    return "https://" + match.group(1).lower() if match else None


def _get_json(url, timeout, opener=urlopen):
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "MatrixFlow-API-Ingress/1"})
    with opener(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError("HTTP status " + str(response.status) + " for " + url)
        return json.loads(response.read().decode("utf-8"))


def probe_public_api(base_url, timeout=8, opener=urlopen):
    """Require public HTTPS health and model-catalogue responses."""
    if not isinstance(base_url, str) or not base_url.startswith("https://") or not base_url.endswith(".trycloudflare.com"):
        raise ValueError("invalid Cloudflare Quick Tunnel API URL")
    health = _get_json(base_url + "/health", timeout, opener)
    if not isinstance(health, dict) or not health.get("ok"):
        raise RuntimeError("public /health did not report ok=true")
    catalogue = _get_json(base_url + "/v1/models", timeout, opener)
    models = catalogue.get("data") if isinstance(catalogue, dict) else None
    if not isinstance(models, list) or len(models) != 9:
        raise RuntimeError("public /v1/models did not return the expected nine-model catalogue")
    return {"health": "pass", "models": len(models)}


def write_state(path, *, generation, status, url=None, detail=None):
    if status not in ("starting", "ready", "restarting", "failed", "stopped"):
        raise ValueError("invalid state")
    payload = {"generation": generation, "status": status, "url": url,
               "detail": detail, "updated_at": time.time()}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(temporary, target)


def _reader(pipe, output):
    try:
        for line in iter(pipe.readline, ""):
            output.put(line.rstrip("\r\n"))
    finally:
        output.put(None)


def _stop(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def supervise(args):
    stopped = threading.Event()
    def request_stop(_signum, _frame):
        stopped.set()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    generation = 0
    restarts = 0
    while not stopped.is_set():
        write_state(args.state_file, generation=generation, status="starting")
        print(json.dumps({"event": "API_INGRESS_STARTING", "restart": restarts}), flush=True)
        try:
            process = subprocess.Popen(
                ["cloudflared", "tunnel", "--no-autoupdate", "--url", args.local_url, "--loglevel", "info"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
        except OSError as exc:
            write_state(args.state_file, generation=generation, status="failed", detail=str(exc)[:240])
            return 1

        output = queue.Queue()
        threading.Thread(target=_reader, args=(process.stdout, output), daemon=True).start()
        endpoint = None
        ready = False
        last_probe = 0.0
        failure = "Cloudflare URL not announced"
        startup_deadline = time.monotonic() + args.startup_timeout

        while not stopped.is_set() and process.poll() is None:
            try:
                line = output.get(timeout=0.5)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                print("[cloudflared] " + line[:1200], flush=True)
                if endpoint is None:
                    endpoint = endpoint_from_line(line)
                    if endpoint:
                        print(json.dumps({"event": "API_INGRESS_URL_ANNOUNCED", "url": endpoint}), flush=True)

            now = time.monotonic()
            if endpoint and (not ready or now - last_probe >= args.check_interval):
                try:
                    result = probe_public_api(endpoint, timeout=args.request_timeout)
                    if not ready:
                        generation += 1
                        ready = True
                        write_state(args.state_file, generation=generation, status="ready", url=endpoint)
                        print(json.dumps({"event": "API_INGRESS_READY", "generation": generation,
                                          "url": endpoint, "probe": result}), flush=True)
                    else:
                        print(json.dumps({"event": "API_INGRESS_HEALTH_PASS", "url": endpoint,
                                          "probe": result}), flush=True)
                    last_probe = now
                    failure = ""
                except (OSError, URLError, HTTPError, TimeoutError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
                    failure = type(exc).__name__ + ": " + str(exc)[:240]
                    if ready:
                        print(json.dumps({"event": "API_INGRESS_HEALTH_FAILED", "url": endpoint,
                                          "detail": failure}), flush=True)
                        break
                    if now >= startup_deadline:
                        print(json.dumps({"event": "API_INGRESS_PUBLIC_PROBE_TIMEOUT",
                                          "url": endpoint, "detail": failure}), flush=True)
                        break
                    print("Waiting for public API readiness: " + failure, flush=True)
            elif not endpoint and now >= startup_deadline:
                failure = "Cloudflare did not announce a Quick Tunnel URL before timeout"
                break

        if stopped.is_set():
            _stop(process)
            break
        _stop(process)
        write_state(args.state_file, generation=generation, status="restarting", detail=failure)
        print(json.dumps({"event": "API_INGRESS_RESTART", "generation": generation,
                          "restart": restarts + 1, "detail": failure}), flush=True)
        restarts += 1
        if restarts > args.max_restarts:
            write_state(args.state_file, generation=generation, status="failed", detail=failure)
            print("API_INGRESS_RESTART_LIMIT_EXCEEDED", flush=True)
            return 1
        stopped.wait(args.restart_delay)

    write_state(args.state_file, generation=generation, status="stopped")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-url", default="http://127.0.0.1:8080")
    parser.add_argument("--state-file", required=True)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--request-timeout", type=float, default=10)
    parser.add_argument("--check-interval", type=float, default=20)
    parser.add_argument("--restart-delay", type=float, default=3)
    parser.add_argument("--max-restarts", type=int, default=20)
    args = parser.parse_args()
    if any(x <= 0 for x in (args.startup_timeout, args.request_timeout, args.check_interval, args.restart_delay)):
        parser.error("timeouts and intervals must be positive")
    if args.max_restarts < 0:
        parser.error("--max-restarts cannot be negative")
    raise SystemExit(supervise(args))


if __name__ == "__main__":
    main()
