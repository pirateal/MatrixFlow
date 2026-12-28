#!/usr/bin/env python3
"""Local four-worker integration test for simultaneous routed TCP streams."""
import threading
import time

from reverse_tcp_bridge import BridgeController, run_worker_session


def main():
    repo = "local/matrixflow-test"
    run_id = "local-run-004"
    workers = ["worker-01", "worker-02", "worker-03", "worker-04"]
    routes = {"worker-01": "worker-03", "worker-02": "worker-04"}
    controller = BridgeController(
        workers, repo, run_id, "local", "local-sha",
        source_workers=["worker-01", "worker-02"],
        routes=routes, expected_reports=4,
        auth_validator=lambda *args: None, port=0
    )
    port = controller.start()
    url = "ws://127.0.0.1:%d/mfrpc" % port
    errors = []
    results = {}

    def run(name, role, target=None, streams=1):
        try:
            github_token = "local-worker-token-" + name + "-" + ("x" * 40)
            results[name] = run_worker_session(
                url, github_token, repo, run_id, name, role,
                target_worker=target, streams=streams, timeout=45
            )
        except Exception as exc:
            errors.append((name, repr(exc)))

    threads = [
        threading.Thread(target=run, args=("worker-03", "target"), daemon=True),
        threading.Thread(target=run, args=("worker-04", "target"), daemon=True),
        threading.Thread(target=run, args=("worker-01", "source", "worker-03", 2), daemon=True),
        threading.Thread(target=run, args=("worker-02", "source", "worker-04", 2), daemon=True),
    ]
    try:
        for thread in threads:
            thread.start()
        if not controller.ready.wait(20):
            raise AssertionError("all four worker reverse links did not authenticate")
        if not controller.result.wait(40):
            raise AssertionError(
                "controller received only %d of 4 route reports" % len(controller.result_record)
            )
        time.sleep(0.2)
        reports = controller.result_record
        assert len(reports) == 4, reports
        assert set(reports) == {
            "worker-01-0", "worker-01-1", "worker-02-0", "worker-02-1"
        }
        assert all(item["bytes"] > 262000 for item in reports.values())
        assert all(len(item["sha256"]) == 64 for item in reports.values())
        print("FOUR_WORKER_CONCURRENT_REMOTE_ROUTE_LOCAL_PASS", reports)
    finally:
        controller.close()
        for thread in threads:
            thread.join(12)

    assert all(not thread.is_alive() for thread in threads), "worker thread did not stop"
    assert not errors, "worker errors: " + repr(errors)
    assert results["worker-01"]["streams"] == 2
    assert results["worker-02"]["streams"] == 2
    assert results["worker-03"]["service_pass"]
    assert results["worker-04"]["service_pass"]
    print("FOUR_WORKER_REVERSE_LINK_LOCAL_INTEGRATION_PASS", results)


if __name__ == "__main__":
    main()
