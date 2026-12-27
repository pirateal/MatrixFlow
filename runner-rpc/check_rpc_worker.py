#!/usr/bin/env python3
"""Require evidence that this runner performed a remote GGML graph computation."""
from __future__ import annotations

import argparse
import json
import pathlib
import re


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", type=int, required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--output", default="worker-rpc-proof.json")
    args = parser.parse_args()

    status = json.loads(pathlib.Path(args.status).read_text())
    log = pathlib.Path(args.log).read_text(errors="replace")
    graph_lines = [
        line for line in log.splitlines()
        if re.search(r"GRAPH_COMPUTE", line, flags=re.IGNORECASE)
    ]
    other_rpc_lines = [
        line for line in log.splitlines()
        if re.search(
            r"ALLOC_BUFFER|GET_ALLOC_SIZE|SET_TENSOR|GET_TENSOR|"
            r"GET_DEVICE_MEMORY|client connected",
            line,
            flags=re.IGNORECASE,
        )
    ]

    proof = {
        "runner_node": args.node,
        "coordinator_status": status.get("status"),
        "graph_compute_commands": len(graph_lines),
        "other_rpc_activity_lines": len(other_rpc_lines),
        "rpc_server_started": "Starting RPC server" in log,
        "loopback_only": "127.0.0.1:50052" in log,
        "proof": "PASS" if status.get("status") == "PASS" and graph_lines else "FAIL",
        "sample_graph_compute": graph_lines[:5],
    }
    pathlib.Path(args.output).write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof, indent=2))
    if proof["proof"] != "PASS":
        raise SystemExit(
            f"Runner {args.node} did not show a successful RPC graph-compute command."
        )


if __name__ == "__main__":
    main()
