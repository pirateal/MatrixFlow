#!/usr/bin/env python3
"""Four-worker routed-device integration through existing authenticated MuxTunnel.

Four independent worker sessions connect to one local controller. Each worker
originates two concurrent streams to its paired peer using virtual IPv4
addresses; all payloads are byte- and SHA-256-verified by the bridge.
"""
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from reverse_tcp_bridge import BridgeController, run_worker_session
from secure_tls_stream import certificate_sha256
from virtual_port_map import VirtualPortRegistry


def main():
    repo = "local/matrixflow-routed-device-test"
    run_id = "local-routed-device-run-004"
    workers = ["farm-a-x86", "farm-a-arm", "farm-b-x86", "farm-b-arm"]
    routes = {
        "farm-a-x86": "farm-b-x86",
        "farm-b-x86": "farm-a-x86",
        "farm-a-arm": "farm-b-arm",
        "farm-b-arm": "farm-a-arm",
    }
    registry = VirtualPortRegistry(workers, network="10.64.0.0/24")
    with tempfile.TemporaryDirectory() as temp_dir:
        cert, key = Path(temp_dir) / "controller.crt", Path(temp_dir) / "controller.key"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
            "-nodes", "-days", "1", "-keyout", str(key), "-out", str(cert),
            "-subj", "/CN=matrixflow-routed-device-local",
            "-addext", "basicConstraints=critical,CA:FALSE",
            "-addext", "keyUsage=critical,digitalSignature,keyEncipherment",
            "-addext", "extendedKeyUsage=serverAuth",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.chmod(key, 0o600)
        fingerprint = certificate_sha256(cert)
        controller = BridgeController(
            workers, repo, run_id, "local", "local-sha",
            certfile=str(cert), keyfile=str(key),
            source_workers=workers, routes=routes, expected_reports=8,
            auth_validator=lambda *args: None, port=0, virtual_ports=registry,
        )
        port = controller.start()
        url = "ws://127.0.0.1:%d/mfrpc" % port
        errors, results = [], {}

        def run_worker(worker):
            target = routes[worker]
            try:
                token = "local-token-" + worker + "-" + ("z" * 48)
                results[worker] = run_worker_session(
                    url, token, repo, run_id, worker, "peer",
                    target_worker=target,
                    target_address=registry.address_for(target),
                    streams=2, timeout=65, tls_fingerprint=fingerprint,
                )
            except Exception as exc:
                errors.append((worker, repr(exc)))

        threads = [
            threading.Thread(target=run_worker, args=(worker,), daemon=True)
            for worker in workers
        ]
        try:
            for thread in threads:
                thread.start()
            if not controller.ready.wait(25):
                raise AssertionError("all four authenticated worker links did not form")
            if not controller.result.wait(55):
                raise AssertionError(
                    "received %d of 8 routed stream reports" % len(controller.result_record)
                )
            time.sleep(0.25)
            reports = controller.result_record
            expected_ids = {worker + "-" + str(i) for worker in workers for i in range(2)}
            assert set(reports) == expected_ids, reports
            assert {item["source"] for item in reports.values()} == set(workers)
            assert all((1 << 20) <= item["bytes"] <= (2 << 20) for item in reports.values()), reports
            assert all(len(item["sha256"]) == 64 for item in reports.values())
            assert all(item.get("elapsed_ms", 0) > 0 for item in reports.values()), reports
            assert all(item.get("request_bytes") == item["bytes"] for item in reports.values()), reports
            wall_seconds = controller.last_report_at - controller.first_route_at
            application_bytes = sum(
                item["request_bytes"] + item["bytes"] for item in reports.values()
            )
            assert wall_seconds > 0 and application_bytes > 0
            print("ROUTED_FABRIC_BANDWIDTH", {
                "streams": len(reports),
                "application_bytes_both_directions": application_bytes,
                "wall_seconds": round(wall_seconds, 6),
                "aggregate_application_mib_s": round(
                    application_bytes / wall_seconds / (1024 * 1024), 3
                ),
            })
            print("FOUR_WORKER_MIRRORED_ROUTED_FABRIC_PASS")
            print("VIRTUAL_NETWORK", registry.snapshot())
            print("ROUTED_STREAM_REPORTS", reports)
        finally:
            controller.close()
            for thread in threads:
                thread.join(15)

        assert all(not thread.is_alive() for thread in threads), "worker session did not stop"
        assert not errors, "worker errors: " + repr(errors)
        assert set(results) == set(workers), results
        assert all(results[w]["route_pass"] and results[w]["streams"] == 2 for w in workers)
        print("FOUR_WORKER_AUTHENTICATED_BIDIRECTIONAL_PASS", {
            w: {"streams": results[w]["streams"], "target": routes[w]}
            for w in workers
        })


if __name__ == "__main__":
    main()
