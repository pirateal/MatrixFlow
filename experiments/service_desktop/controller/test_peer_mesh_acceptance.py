import json
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
from verify_peer_mesh_reports import analyze_reports


def host(architecture):
    return {
        "host_supported": True,
        "architecture": architecture,
        "os": {"id": "ubuntu", "version_id": "24.04"},
    }


def report(worker_id, architecture, targets):
    return {
        "worker_id": worker_id,
        "host": host(architecture),
        "peer_routes": [
            {
                "target_worker_id": target,
                "service": "matrixflow_echo",
                "bytes_verified": 65537,
                "peer_seed": 9,
                "sha256": "a" * 64,
                "elapsed_seconds": 0.01,
                "mib_per_second": 6.25,
            }
            for target in targets
        ],
    }


def write_reports(tmp_path, reports):
    paths = []
    for worker_id, payload in reports.items():
        path = tmp_path / (worker_id + ".json")
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)
    return paths


def test_accepts_complete_mixed_architecture_bidirectional_mesh(tmp_path):
    paths = write_reports(tmp_path, {
        "x86-worker": report("x86-worker", "x86_64", ["arm-worker", "arm-worker-2"]),
        "arm-worker": report("arm-worker", "aarch64", ["x86-worker", "arm-worker-2"]),
        "arm-worker-2": report("arm-worker-2", "aarch64", ["x86-worker", "arm-worker"]),
    })
    result = analyze_reports(paths)
    assert result["status"] == "PASS"
    assert result["worker_count"] == 3
    assert result["directed_route_count"] == 6
    assert result["bidirectional_pairs"] == 3
    assert result["payload_bytes"] == 65537


def test_rejects_missing_reverse_route(tmp_path):
    paths = write_reports(tmp_path, {
        "x86-worker": report("x86-worker", "x86_64", ["arm-worker"]),
        "arm-worker": report("arm-worker", "aarch64", []),
    })
    with pytest.raises(ValueError, match="missing_directed_routes"):
        analyze_reports(paths)


def test_rejects_mismatched_payload_evidence(tmp_path):
    first = report("x86-worker", "x86_64", ["arm-worker"])
    second = report("arm-worker", "aarch64", ["x86-worker"])
    second["peer_routes"][0]["sha256"] = "b" * 64
    paths = write_reports(tmp_path, {"x86-worker": first, "arm-worker": second})
    with pytest.raises(ValueError, match="inconsistent byte count"):
        analyze_reports(paths)


def test_rejects_unsupported_host_profile(tmp_path):
    first = report("x86-worker", "x86_64", ["arm-worker"])
    second = report("arm-worker", "aarch64", ["x86-worker"])
    second["host"]["host_supported"] = False
    paths = write_reports(tmp_path, {"x86-worker": first, "arm-worker": second})
    with pytest.raises(ValueError, match="not a supported"):
        analyze_reports(paths)
