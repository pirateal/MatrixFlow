#!/usr/bin/env python3
"""Cross-runner S60 typed-graph qualification using MatrixFlow's existing reverse-link fabric."""
from __future__ import annotations

import argparse
import json
import os
import time

from remote_s60_graph import (
    GraphService, WORKERS, SERVICE, VPORT, make_graph, make_task,
    recv_json_frame, send_json_frame, verify_result, run_peer,
)
from reverse_tcp_bridge import (
    BridgeController, find_rendezvous, publish_rendezvous,
)
from secure_tls_stream import certificate_sha256
from virtual_port_map import VirtualPortRegistry
from ingress_watchdog import read_ready_state


def run_controller(args):
    registry = VirtualPortRegistry(WORKERS, port_services={VPORT: SERVICE})
    routes = {WORKERS[0]: WORKERS[1], WORKERS[1]: WORKERS[0]}
    controller = BridgeController(
        list(WORKERS), args.repo, args.run_id, args.branch, args.head_sha,
        certfile=args.tls_cert, keyfile=args.tls_key,
        source_workers=list(WORKERS), routes=routes, expected_reports=2,
        auth_validator=None, bind="127.0.0.1", port=args.port,
        virtual_ports=registry,
    )
    controller.start()
    try:
        state = read_ready_state(args.public_url_file, timeout=args.ingress_timeout)
        publish_rendezvous(
            state["url"], args.github_token, args.repo, args.run_id,
            args.issue_number, list(WORKERS), args.timeout + 90,
            args.branch, args.head_sha,
            tls_fingerprint=certificate_sha256(args.tls_cert),
        )
        print("REMOTE_S60_GRAPH_CONTROLLER_READY", json.dumps({
            "url": state["url"], "ingress_generation": state["generation"],
            "workers": list(WORKERS), "routes": routes,
            "tls_fingerprint": certificate_sha256(args.tls_cert),
        }, sort_keys=True), flush=True)
        if not controller.ready.wait(args.timeout):
            raise TimeoutError("both independent graph workers did not authenticate")
        print("REMOTE_S60_GRAPH_BOTH_WORKERS_AUTHENTICATED", flush=True)
        if not controller.result.wait(args.timeout):
            raise TimeoutError(
                f"received {len(controller.result_record)} of 2 graph result reports"
            )
        time.sleep(1.5)
        if len(controller.result_record) != 2:
            raise AssertionError("expected exactly two authenticated graph reports")
        print("CROSS_RUNNER_AUTHENTICATED_S60_TYPED_GRAPH_PASS", json.dumps({
            "reports": controller.result_record,
            "workers": list(WORKERS),
            "routes": routes,
            "ingress_generation": state["generation"],
        }, sort_keys=True), flush=True)
        return 0
    finally:
        controller.close()


def run_worker(args):
    record = find_rendezvous(
        args.github_token, args.repo, args.run_id, args.issue_number,
        args.timeout, require_tls=True, return_record=True,
    )
    if set(record.get("workers", [])) != set(WORKERS):
        raise PermissionError("rendezvous worker roster mismatch")
    target = WORKERS[1] if args.node_id == WORKERS[0] else WORKERS[0]
    address = VirtualPortRegistry(
        WORKERS, port_services={VPORT: SERVICE}
    ).address_for(target)
    result = run_peer(
        record["url"], args.github_token, args.repo, args.run_id,
        args.node_id, target, address, record["tls_fingerprint"],
        timeout=args.timeout,
    )
    print("CROSS_RUNNER_S60_GRAPH_WORKER_COMPLETE",
          json.dumps(result, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    controller = sub.add_parser("controller")
    for name, default in (
        ("github-token", os.getenv("GITHUB_TOKEN")),
        ("repo", os.getenv("GITHUB_REPOSITORY")),
        ("run-id", os.getenv("GITHUB_RUN_ID")),
        ("branch", os.getenv("GITHUB_REF_NAME")),
        ("head-sha", os.getenv("GITHUB_SHA")),
    ):
        controller.add_argument("--" + name, default=default)
    controller.add_argument("--tls-cert", required=True)
    controller.add_argument("--tls-key", required=True)
    controller.add_argument("--public-url-file", required=True)
    controller.add_argument("--issue-number", type=int, default=526)
    controller.add_argument("--port", type=int, default=8766)
    controller.add_argument("--timeout", type=int, default=420)
    controller.add_argument("--ingress-timeout", type=int, default=120)

    worker = sub.add_parser("worker")
    worker.add_argument("--node-id", choices=WORKERS, required=True)
    worker.add_argument("--github-token", default=os.getenv("GITHUB_TOKEN"))
    worker.add_argument("--repo", default=os.getenv("GITHUB_REPOSITORY"))
    worker.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID"))
    worker.add_argument("--issue-number", type=int, default=526)
    worker.add_argument("--timeout", type=int, default=420)

    args = parser.parse_args()
    if not all((args.github_token, args.repo, args.run_id)):
        parser.error("GitHub token, repository and run ID are required")
    if args.mode == "controller":
        if not all((args.branch, args.head_sha)):
            parser.error("controller requires branch and head SHA")
        if args.timeout <= 0 or args.ingress_timeout <= 0:
            parser.error("timeouts must be positive")
        raise SystemExit(run_controller(args))
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    run_worker(args)


if __name__ == "__main__":
    main()
