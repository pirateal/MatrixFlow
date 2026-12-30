#!/usr/bin/env python3
"""Record live TCP health for the four authenticated reverse RPC tunnels."""
import argparse
import datetime as dt
import json
import pathlib
import socket
import time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", default="51000,51001,51002,51003")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--output", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--timeout", type=float, default=1.0)
    args = ap.parse_args()
    ports = [int(x) for x in args.ports.split(",") if x]
    path = pathlib.Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        cycle = time.monotonic()
        for port in ports:
            started = time.monotonic()
            state, error = "up", None
            try:
                with socket.create_connection((args.host, port), timeout=args.timeout):
                    pass
            except OSError as exc:
                state, error = "down", f"{type(exc).__name__}: {exc}"
            record = {
                "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "host": args.host,
                "port": port,
                "state": state,
                "latency_ms": round((time.monotonic() - started) * 1000, 2),
                "error": error,
            }
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\\n")
        delay = args.interval - (time.monotonic() - cycle)
        if delay > 0:
            time.sleep(delay)

if __name__ == "__main__":
    main()
