#!/usr/bin/env python3
import socket
"""Local end-to-end tests for bounded Mandelbrot tile transport and assembly."""
import hashlib
import struct
import tempfile
import threading
from pathlib import Path

from mandelbrot_overlay import (
    MandelbrotTileServer,
    compute_tile,
    request_tile,
    request_tile_batch,
    close_tile_rpc_sessions,
    run_distributed_mandelbrot,
    _compute_reference_image,
    _validate_task,
)

TASK = {
    "task_id": "tile-test-01",
    "x0": 0,
    "y0": 0,
    "width": 64,
    "height": 32,
    "image_width": 64,
    "image_height": 32,
    "max_iter": 48,
}


def start_server(worker_id):
    server = MandelbrotTileServer(("127.0.0.1", 0), worker_id)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    return server, thread


def main():
    # A transport tile may use the entire configured quota, but never exceed it.
    boundary_task = {
        "task_id": "quota-boundary",
        "x0": 0, "y0": 0,
        "width": 1024, "height": 256,
        "image_width": 1024, "image_height": 1024,
        "max_iter": 1,
    }
    _validate_task(boundary_task)
    # UHD transport uses full-width row tiles that remain below 256 KiB.
    uhd_tile = {
        "task_id": "uhd-tile", "x0": 0, "y0": 0,
        "width": 3840, "height": 68,
        "image_width": 3840, "image_height": 2160, "max_iter": 1,
    }
    _validate_task(uhd_tile)
    assert uhd_tile["width"] * uhd_tile["height"] <= 262_144
    try:
        _validate_task(dict(uhd_tile, height=69))
    except ValueError as exc:
        assert "pixel quota" in str(exc)
    else:
        raise AssertionError("oversized UHD tile was accepted")
    # 8K UHD (7680x4320) full-width tiles stay under the 256 Ki-pixel quota.
    uhd8k_tile = {
        "task_id": "uhd8k-tile", "x0": 0, "y0": 0,
        "width": 7680, "height": 34,
        "image_width": 7680, "image_height": 4320, "max_iter": 1,
    }
    _validate_task(uhd8k_tile)
    assert uhd8k_tile["width"] * uhd8k_tile["height"] == 261120
    try:
        _validate_task(dict(uhd8k_tile, height=35))
    except ValueError as exc:
        assert "pixel quota" in str(exc)
    else:
        raise AssertionError("oversized 8K tile was accepted")
    oversized_task = dict(boundary_task, height=257)
    try:
        _validate_task(oversized_task)
    except ValueError as exc:
        assert "pixel quota" in str(exc)
    else:
        raise AssertionError("tile above pixel quota was accepted")

    # A full 1024x1024 serial reference must be chunked below the tile quota.
    full_reference = _compute_reference_image(1024, 1024, 4)
    assert len(full_reference["payload"]) == 1024 * 1024
    assert full_reference["sha256"] == hashlib.sha256(
        full_reference["payload"]
    ).hexdigest()

    first = compute_tile(TASK)
    second = compute_tile(TASK)
    native_first = compute_tile(dict(TASK, backend="native"))
    assert native_first["payload"] == first["payload"]
    assert native_first["sha256"] == first["sha256"]
    assert first["payload"] == second["payload"]
    assert first["sha256"] == hashlib.sha256(first["payload"]).hexdigest()
    assert first["sha256"] == second["sha256"]

    server, thread = start_server("worker-02")
    try:
        response = request_tile(
            "worker-02", "127.0.0.1", TASK,
            port=server.server_address[1], timeout=5,
        )
        assert response["task_id"] == TASK["task_id"]
        assert response["pixels"] == TASK["width"] * TASK["height"]
        assert 0 < response["wire_bytes"] < response["pixels"]
        assert response["compression_ratio"] > 1.0
        assert response["compression_seconds"] >= 0.0
        assert response["decompression_seconds"] >= 0.0
        assert response["sha256"] == first["sha256"]
        reused = request_tile(
            "worker-02", "127.0.0.1", dict(TASK, task_id="tile-test-02"),
            port=server.server_address[1], timeout=5,
        )
        assert reused["connection_reused"] is True
        assert reused["connect_seconds"] == 0.0
        assert reused["sha256"] == first["sha256"]
        batch = request_tile_batch(
            "worker-02", "127.0.0.1",
            [
                dict(TASK, task_id="tile-batch-01"),
                dict(TASK, task_id="tile-batch-02", y0=0),
            ],
            port=server.server_address[1], timeout=5,
        )
        assert len(batch) == 2
        assert [item["task_id"] for item in batch] == [
            "tile-batch-01", "tile-batch-02"
        ]
        assert all(item["sha256"] == first["sha256"] for item in batch)
        assert batch[0]["rpc_call"] is True
        assert batch[0]["batch_tiles"] == 2
        assert batch[0]["connection_reused"] is True
        assert batch[1]["rpc_call"] is False
        assert batch[1]["connection_reused"] is None
        for metric in (
            "connect_seconds", "request_send_seconds",
            "response_header_seconds", "payload_receive_seconds",
            "compression_seconds", "decompression_seconds",
            "round_trip_seconds",
        ):
            assert response[metric] >= 0.0
    finally:
        close_tile_rpc_sessions()
        server.shutdown()
        server.server_close()
        thread.join(1)

    servers = {}
    try:
        for worker in ("worker-02", "worker-03", "worker-04"):
            servers[worker] = start_server(worker)
        port_map = {
            worker: server.server_address[1]
            for worker, (server, _thread) in servers.items()
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = str(Path(temp_dir) / "matrixflow-test.png")
            report = run_distributed_mandelbrot(
                {
                    "worker-01": "127.0.0.1",
                    "worker-02": "127.0.0.1",
                    "worker-03": "127.0.0.1",
                    "worker-04": "127.0.0.1",
                },
                image_width=160,
                image_height=120,
                max_iter=64,
                ports=port_map,
                timeout=10,
                image_path=image_path,
                scheduler="static",
            )
            png = Path(image_path).read_bytes()
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
            assert struct.unpack(">II", png[16:24]) == (160, 120)
            assert report["image_file"]["image_file_bytes"] == len(png)
        assert report["scheduler"] == "static"
        assert report["total_pixels"] == 160 * 120
        assert report["image_sha256"] == report["reference_sha256"]
        assert set(report["tiles"]) == {
            "worker-01", "worker-02", "worker-03", "worker-04"
        }
        assert all(tile["pixels"] == 160 * 30
                   for tile in report["tiles"].values())
        for worker in ("worker-02", "worker-03", "worker-04"):
            tile = report["tiles"][worker]
            assert all(tile[key] >= 0.0 for key in (
                "connect_seconds", "request_send_seconds",
                "response_header_seconds", "payload_receive_seconds",
                "compression_seconds", "decompression_seconds",
                "round_trip_seconds",
            ))
        native_report = run_distributed_mandelbrot(
            {
                "worker-01": "127.0.0.1",
                "worker-02": "127.0.0.1",
                "worker-03": "127.0.0.1",
                "worker-04": "127.0.0.1",
            },
            image_width=512,
            image_height=4096,
            max_iter=8,
            ports=port_map,
            timeout=10,
            scheduler="static",
            compute_backend="native",
            local_slots=2,
            remote_slots=2,
            batch_size=2,
            remote_stream_openers={
                worker: (
                    lambda stream_timeout, port=port_map[worker]:
                    socket.create_connection(("127.0.0.1", port), timeout=stream_timeout)
                )
                for worker in ("worker-02", "worker-03", "worker-04")
            },
            remote_transport="test_stream",
        )
        assert native_report["remote_transport"] == "test_stream"
        assert native_report["compute_backend"] == "native"
        assert native_report["serial_reference_backend"] == "python"
        assert native_report["image_sha256"] == native_report["reference_sha256"]
        assert native_report["native_serial_reference_seconds"] > 0
        assert native_report["native_serial_reference_sha256"] == native_report["image_sha256"]
        assert native_report["end_to_end_speedup_vs_native_serial"] > 0
        assert native_report["worker_slot_limits"] == {
            "worker-01": 2, "worker-02": 2,
            "worker-03": 2, "worker-04": 2,
        }
        assert native_report["batch_size"] == 2
        assert all(tile["tile_count"] == 2
                   for tile in native_report["tiles"].values())
        assert {
            worker: [segment["y0"] for segment in tile["row_segments"]]
            for worker, tile in native_report["tiles"].items()
        } == {
            "worker-01": [0, 2048],
            "worker-02": [512, 2560],
            "worker-03": [1024, 3072],
            "worker-04": [1536, 3584],
        }
        remote_reports = [
            tile for node, tile in native_report["tiles"].items()
            if node != "worker-01"
        ]
        assert all(tile["rpc_calls"] == 1 and tile["rpc_tiles"] == 2
                   for tile in remote_reports)
        opened = sum(tile["new_connections"] for tile in remote_reports)
        reused = sum(tile["reused_connections"] for tile in remote_reports)
        assert opened + reused == sum(tile["rpc_calls"] for tile in remote_reports)
        assert opened == 3
        dynamic_report = run_distributed_mandelbrot(
            {
                "worker-01": "127.0.0.1",
                "worker-02": "127.0.0.1",
                "worker-03": "127.0.0.1",
                "worker-04": "127.0.0.1",
            },
            image_width=512,
            image_height=4096,
            max_iter=8,
            ports=port_map,
            timeout=10,
            scheduler="dynamic",
        )
        assert dynamic_report["scheduler"] == "dynamic"
        assert dynamic_report["tile_count"] == 8
        assert dynamic_report["image_sha256"] == dynamic_report["reference_sha256"]
        assert set(dynamic_report["tiles"]) == {
            "worker-01", "worker-02", "worker-03", "worker-04"
        }
        assert all(tile["tile_count"] >= 1
                   for tile in dynamic_report["tiles"].values())
        assert sum(tile["tile_count"] for tile in dynamic_report["tiles"].values()) == 8
        assert sum(tile["pixels"] for tile in dynamic_report["tiles"].values()) == 512 * 4096
        print("MANDELBROT_DISTRIBUTED_STATIC_PASS", report)
        print("MANDELBROT_DISTRIBUTED_NATIVE_PASS", native_report)
        print("MANDELBROT_DISTRIBUTED_DYNAMIC_PASS", dynamic_report)
    finally:
        for server, thread in servers.values():
            server.shutdown()
            server.server_close()
            thread.join(1)


if __name__ == "__main__":
    main()


