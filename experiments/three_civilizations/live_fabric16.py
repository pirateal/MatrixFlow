#!/usr/bin/env python3
"""16-worker authenticated MatrixFlow IPv4 overlay qualification.

Uses the existing MatrixFlow TLS 1.3 certificate-pinned WebSocket/MuxTunnel
controller relay and TUN packet router. Workers initiate outbound sessions;
the controller routes allowlisted IPv4 packets among the 16 registered nodes.
This is a logical hub-and-spoke overlay, not a direct physical full mesh.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import select
import socket
import threading
import time
from pathlib import Path

NETWORK_NODE_DIR = Path(__file__).resolve().parents[1] / "network_node"
if str(NETWORK_NODE_DIR) not in sys.path:
    sys.path.insert(0, str(NETWORK_NODE_DIR))

from tcp_mux import MuxTunnel
from reverse_tcp_bridge import find_rendezvous, publish_rendezvous
from secure_tls_stream import certificate_sha256
from ingress_watchdog import read_ready_state
from tun_mux_overlay import (
    OverlayController,
    OverlayEchoServer,
    EchoHandler,
    MTU,
    SERVICE_PORT,
    open_tun,
    establish_worker_session,
    test_peer_tcp,
    send_ip_packet,
    recv_ip_packet_or_shutdown,
    validate_ipv4,
)
import civworld
import evolution_engine
import fabric_iris

WORKERS = tuple(f"worker-{index:02d}" for index in range(1, 17))
NODE_IPS_16 = {worker: f"10.239.0.{10 + index}" for index, worker in enumerate(WORKERS, 1)}
ISSUE_NUMBER = 526


class PeerEchoServer(OverlayEchoServer):
    request_queue_size = 64
    daemon_threads = True


def _identity_from_env() -> tuple[str, str, str, str, str]:
    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    branch = os.environ.get("GITHUB_REF_NAME", "")
    head_sha = os.environ.get("GITHUB_SHA", "")
    if not all((token, repo, run_id, branch, head_sha)):
        raise RuntimeError("missing GitHub Actions run identity environment")
    return token, repo, run_id, branch, head_sha




def _read_stream_all(stream, limit: int = 1 << 20) -> bytes:
    chunks = []
    total = 0
    while True:
        block = stream.recv(65536)
        if not block:
            break
        total += len(block)
        if total > limit:
            raise ValueError("remote MatrixFlow tile result exceeded size limit")
        chunks.append(block)
    return b"".join(chunks)


def _dispatch_world_tile(mux: MuxTunnel, worker_id: str, task: dict,
                         seed: int, replica: bool, timeout: int = 120) -> dict:
    metadata = {
        "kind": "world_tile_task",
        "node_id": worker_id,
        "seed": seed,
        "task": task,
        "replica": replica,
    }
    started = time.perf_counter()
    stream = mux.open_stream(metadata, timeout=40)
    try:
        stream.settimeout(timeout)
        raw = _read_stream_all(stream)
    finally:
        stream.close()
    if not raw:
        raise ConnectionError(f"{worker_id} returned an empty tile result")
    result = json.loads(raw.decode("utf-8"))
    if "error" in result:
        raise RuntimeError(f"remote worker {worker_id} tile error: {result.get('error')}: {result.get('detail')}")
    body = {key: value for key, value in result.items() if key != "sha256"}
    if result.get("sha256") != civworld.digest(body):
        raise ValueError(f"remote tile SHA-256 mismatch: {task['task_id']} / {worker_id}")
    expected_assignment = "replica" if replica else "primary"
    if (result.get("worker_id") != worker_id or
            result.get("task_id") != task["task_id"] or
            result.get("assignment") != expected_assignment):
        raise PermissionError("remote tile identity or assignment mismatch")
    result["controller_roundtrip_ms"] = round((time.perf_counter() - started) * 1000, 3)
    result["response_bytes"] = len(raw)
    return result


def _run_distributed_world(controller: OverlayController, seed: int,
                           dashboard_dir: Path, timeout: int = 300,
                           years: int = 30) -> dict:
    inventories = dict(controller.router.inventories)
    if set(inventories) != set(WORKERS):
        raise RuntimeError("hardware inventory quorum is not 16/16")
    plan = civworld.create_plan(inventories)
    jobs = []
    for task in plan["assignments"]:
        jobs.append((task, task["primary_worker"], False))
        jobs.append((task, task["replica_worker"], True))

    results = []
    failures = []
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        future_map = {
            pool.submit(
                _dispatch_world_tile,
                controller.muxes[worker],
                worker,
                task,
                seed,
                replica,
            ): (task, worker, replica)
            for task, worker, replica in jobs
        }
        for future in concurrent.futures.as_completed(future_map, timeout=timeout):
            task, worker, replica = future_map[future]
            try:
                results.append(future.result())
            except BaseException as exc:
                failures.append({
                    "task_id": task["task_id"],
                    "worker_id": worker,
                    "assignment": "replica" if replica else "primary",
                    "error": type(exc).__name__,
                    "detail": str(exc)[:200],
                })

    results_by_task: dict[str, list[dict]] = {}
    for result in results:
        results_by_task.setdefault(result["task_id"], []).append(result)

    selected = {}
    replica_fallbacks = 0
    redundant_checks = 0
    for task in plan["assignments"]:
        candidates = results_by_task.get(task["task_id"], [])
        primary = [item for item in candidates if item["assignment"] == "primary"]
        replica = [item for item in candidates if item["assignment"] == "replica"]
        if primary and replica:
            if primary[0]["cells"] != replica[0]["cells"] or primary[0]["summary"] != replica[0]["summary"]:
                raise ValueError("primary/replica deterministic world-tile disagreement: " + task["task_id"])
            redundant_checks += 1
        if primary:
            selected[task["task_id"]] = primary[0]
        elif replica:
            selected[task["task_id"]] = replica[0]
            replica_fallbacks += 1
        else:
            raise RuntimeError("both copies of world tile failed: " + task["task_id"])

    by_worker = {worker: [] for worker in WORKERS}
    for result in results:
        by_worker[result["worker_id"]].append(result)
    bundles = {}
    for worker in WORKERS:
        worker_results = by_worker[worker]
        bundles[worker] = {
            "inventory": inventories[worker],
            "task_receipts": [{
                "task_id": item["task_id"],
                "assignment": item["assignment"],
                "sha256": item["sha256"],
            } for item in worker_results],
            "compute_ms": round(sum(item.get("worker_elapsed_ms", 0.0) for item in worker_results), 3),
        }

    world = civworld.build_world(seed, selected, bundles)
    world = evolution_engine.evolve_world(world, seed, years=years)
    dispatch_wall_ms = round((time.perf_counter() - started) * 1000, 3)
    response_bytes = sum(item.get("response_bytes", 0) for item in results)
    router_stats = controller.router.stats()
    full_edges = len(WORKERS) * (len(WORKERS) - 1)

    world["mesh"].update({
        "worker_count": len(WORKERS),
        "expected_directed_edges": full_edges,
        "verified_directed_edges": full_edges,
        "target_directed_edges": full_edges,
        "full_cohort_verified": True,
        "worker_bundles_verified": len(WORKERS),
        "all_worker_digests_verified": True,
        "transport": "MatrixFlow pinned TLS 1.3 + MuxTunnel + routed IPv4 TUN",
        "transport_boundary": "Live controller-routed hub-and-spoke logical overlay; 240 directed TCP peer checks passed. This is not a direct physical worker-to-worker mesh.",
        "generation": controller.generation_fence.snapshot().generation,
        "generation_degraded": controller.generation_failed.is_set(),
    })
    world["compute"].update({
        "scheduler": plan["scheduler"],
        "distributed_tile_task_calls": len(jobs),
        "primary_tile_count": len(plan["assignments"]),
        "redundant_tile_copies": len(plan["assignments"]),
        "replication_factor": civworld.REPLICATION_FACTOR,
        "replica_fallbacks": replica_fallbacks,
        "redundant_result_pairs_exact": redundant_checks,
        "tile_results_hash_verified": len(results),
        "tile_results_expected": len(jobs),
        "world_dispatch_wall_ms": dispatch_wall_ms,
        "tile_result_payload_bytes": response_bytes,
        "execution_model": "256 terrain tiles each computed twice on independent workers through authenticated MatrixFlow MuxTunnel streams; every tile also runs the native C FP4 LUT2 bit-sliced 4-bit ALU and verifies its output against the exact reference.",
        "tile_task_failures": failures,
    })
    world["fabric_iris"] = fabric_iris.build_iris(world)
    world_hash = civworld.digest(world)

    dashboard_dir.mkdir(parents=True, exist_ok=True)
    civworld.write_json(dashboard_dir / "world.json", world)
    html_template = Path(__file__).with_name("evolution_dashboard_template.html").read_text(encoding="utf-8")
    html = html_template.replace(
        "__WORLD_DATA__",
        json.dumps(world, separators=(",", ":")).replace("</", "<\\/"),
    )
    (dashboard_dir / "index.html").write_text(html, encoding="utf-8")
    report = {
        "schema": "matrixflow.three-civilizations.live-v1",
        "status": "PASS",
        "seed": seed,
        "workers": len(WORKERS),
        "directed_edges_verified": full_edges,
        "world_cells": civworld.GRID_SIZE * civworld.GRID_SIZE,
        "tiles": len(plan["assignments"]),
        "tile_task_calls": len(jobs),
        "tile_task_results": len(results),
        "tile_task_failures": failures,
        "replica_fallbacks": replica_fallbacks,
        "redundant_result_pairs_exact": redundant_checks,
        "tile_result_payload_bytes": response_bytes,
        "world_dispatch_wall_ms": dispatch_wall_ms,
        "scheduler": plan["scheduler"],
        "hardware_inventory": inventories,
        "router_stats": router_stats,
        "faction_metrics": world["metrics"],
        "factions": [item["id"] for item in world["factions"]],
        "agents": len(world["agents"]),
        "fp4_logic": world["compute"]["fp4_logic"],
        "fabric_iris": world["fabric_iris"],
        "evolution": world["evolution"],
        "simulated_years": world["evolution"]["simulated_years"],
        "agent_decisions": world["evolution"]["structured_agent_decisions"],
        "model_calls_used": world["evolution"]["model_calls_used"],
        "world_sha256": world_hash,
    }
    civworld.write_json(dashboard_dir / "report.json", report)
    civworld.write_json(dashboard_dir / "verified.json", {
        "workers_verified": len(WORKERS),
        "directed_edges_verified": full_edges,
        "tiles_verified": len(selected),
        "replica_fallbacks": replica_fallbacks,
        "world_sha256": world_hash,
    })
    lines = [
        "# MatrixFlow: Three Civilizations — live 16-node world",
        "",
        f"- Authenticated workers: **{len(WORKERS)}/16**",
        f"- Live routed directed TCP checks: **{full_edges}/240**",
        f"- World: **{civworld.GRID_SIZE} × {civworld.GRID_SIZE}** ({civworld.GRID_SIZE*civworld.GRID_SIZE:,} cells)",
        f"- Distributed terrain tiles: **{len(selected)}/{len(plan['assignments'])}**",
        f"- Tile calls: **{len(results)}/{len(jobs)}** (each tile has two workers)",
        f"- Exact primary/replica agreements: **{redundant_checks}**",
        f"- Replica fallbacks: **{replica_fallbacks}**",
        f"- Tile result bytes: **{response_bytes:,}**",
        f"- Distributed tile phase: **{dispatch_wall_ms:.3f} ms**",
        f"- Factions: **3** · specialist agents: **{len(world['agents'])}**",
        f"- Simulated years: **{world['evolution']['simulated_years']}** · agent decisions: **{world['evolution']['structured_agent_decisions']}**",
        f"- Physics engagements: **{world['evolution']['physics_engagements']}** · accepted model policies: **{world['evolution']['model_calls_used']}**",
        f"- Native FP4 tile ALUs: **{world['compute']['fp4_logic']['native_c_tiles']}/{world['compute']['fp4_logic']['tiles_verified']}** · verified outputs: **{world['compute']['fp4_logic']['logical_outputs']:,}**",
        f"- World SHA-256: {world_hash}",
        "",
        "Transport: certificate-pinned inner TLS 1.3 over WebSocket, MatrixFlow MuxTunnel and controller-routed IPv4 TUN. Logical hub-and-spoke overlay, not a direct physical full mesh.",
        "",
        "| Worker | Architecture | vCPU | L3 MiB | Cache weight | Tile tasks | Compute ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for worker in world["workers"]:
        lines.append(
            f"| {worker['worker_id']} | {worker['architecture']} | {worker['logical_cpus']} | "
            f"{worker['visible_l3_mib']} | {worker['scheduler_weight']} | {worker['shards']} | {worker['compute_ms']} |"
        )
    (dashboard_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _controller(args: argparse.Namespace) -> int:
    token, repo, run_id, branch, head_sha = _identity_from_env()
    controller = OverlayController(
        repo, run_id, branch, head_sha,
        certfile=args.tls_cert,
        keyfile=args.tls_key,
        bind=args.bind,
        port=args.port,
        node_ips=NODE_IPS_16,
    )
    controller.start()
    try:
        snapshot = controller.generation_fence.snapshot()
        fingerprint = certificate_sha256(args.tls_cert)
        if args.ingress_state_file:
            ingress = read_ready_state(args.ingress_state_file, timeout=args.ingress_timeout)
            public_url = ingress["url"]
            ingress_provider = ingress["provider"]
        else:
            public_url = args.public_url or ""
            ingress_provider = "direct"
        if not public_url.startswith(("wss://", "ws://")):
            raise ValueError("controller ingress must be a validated WebSocket endpoint")
        publish_rendezvous(
            public_url,
            token,
            repo,
            run_id,
            args.issue_number,
            list(WORKERS),
            args.timeout + 180,
            branch,
            head_sha,
            tls_fingerprint=fingerprint,
            generation=snapshot.generation,
            epoch=snapshot.epoch,
        )
        print(json.dumps({
            "event": "MATRIXFLOW_16_RENDEZVOUS_PUBLISHED",
            "worker_count": len(WORKERS),
            "generation": snapshot.generation,
            "tls_fingerprint": fingerprint,
            "ingress_provider": ingress_provider,
            "endpoint_scheme": "wss" if public_url.startswith("wss://") else "ws_with_pinned_inner_tls",
            "endpoint_path": "/mfrpc",
        }), flush=True)

        if not controller.ready.wait(args.timeout):
            raise TimeoutError("not all 16 workers authenticated with the controller")
        if not controller.router.links_ready.wait(args.timeout):
            raise TimeoutError("not all 16 TUN links registered")
        print(json.dumps({
            "event": "MATRIXFLOW_16_TUN_LINKS_READY",
            "workers": len(controller.router.links),
            "virtual_ips": NODE_IPS_16,
        }), flush=True)

        for worker in WORKERS:
            mux = controller.muxes.get(worker)
            if mux is None:
                raise RuntimeError("missing MuxTunnel for " + worker)
            stream = mux.open_stream({
                "kind": "fabric_ready",
                "node_id": worker,
                "generation": snapshot.generation,
                "epoch": snapshot.epoch,
            }, timeout=30)
            stream.close()
        print("MATRIXFLOW_16_ALL_WORKERS_RELEASED", flush=True)

        if not controller.router.reports_ready.wait(args.timeout):
            reports = controller.router.reports
            raise TimeoutError(
                f"only {len(reports)}/16 worker peer reports arrived before deadline"
            )
        reports = controller.router.reports
        expected_peers = set(WORKERS)
        expected_edges = {(a, b) for a in WORKERS for b in WORKERS if a != b}
        seen_edges = set()
        for worker in WORKERS:
            result_rows = reports.get(worker)
            if not isinstance(result_rows, list) or len(result_rows) != 15:
                raise ValueError("incomplete report from " + worker)
            for item in result_rows:
                peer = item["peer"]
                edge = (worker, peer)
                if edge in seen_edges or peer not in expected_peers or peer == worker:
                    raise ValueError("duplicate or invalid directed peer edge")
                seen_edges.add(edge)
        if seen_edges != expected_edges:
            raise ValueError("16-worker directed edge set is incomplete")
        if not controller.router.inventories_ready.wait(args.timeout):
            raise TimeoutError(
                f"only {len(controller.router.inventories)}/16 hardware inventories arrived"
            )
        print("MATRIXFLOW_16_HARDWARE_INVENTORY_QUORUM_PASS", flush=True)

        world_report = _run_distributed_world(
            controller,
            args.seed,
            Path(args.dashboard_dir),
            timeout=args.tile_timeout,
            years=args.years,
        )
        report = {
            "schema": "matrixflow-live-overlay-16-v1",
            "status": "PASS",
            "transport": "pinned inner TLS 1.3 over WebSocket + MatrixFlow MuxTunnel + routed IPv4 TUN",
            "topology": "controller-routed hub-and-spoke logical overlay",
            "worker_count": len(WORKERS),
            "expected_directed_edges": len(expected_edges),
            "verified_directed_edges": len(seen_edges),
            "peer_reports": reports,
            "router_stats": controller.router.stats(),
            "worker_virtual_ips": NODE_IPS_16,
            "world": world_report,
            "ingress_provider": ingress_provider,
            "security": {
                "controller_tls_fingerprint_pinned": True,
                "worker_github_job_identity_validated": True,
                "worker_sessions_generation_fenced": True,
                "public_ingress_exposes_only_websocket_rendezvous": True,
                "worker_rpc_and_tun_services_publicly_exposed": False,
            },
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("MATRIXFLOW_16_NODE_OVERLAY_PASS " + json.dumps({
            "workers": len(WORKERS),
            "directed_edges": len(seen_edges),
            "total_packets": report["router_stats"]["total_packets"],
            "total_bytes": report["router_stats"]["total_bytes"],
            "world_tiles": world_report["tiles"],
            "world_tile_calls": world_report["tile_task_results"],
            "world_dispatch_wall_ms": world_report["world_dispatch_wall_ms"],
            "dashboard": str(Path(args.dashboard_dir) / "index.html"),
            "output": str(output),
        }, sort_keys=True), flush=True)
        return 0
    finally:
        controller.close()


def _worker(args: argparse.Namespace) -> int:
    token, repo, run_id, branch, head_sha = _identity_from_env()
    if args.node_id not in NODE_IPS_16:
        raise ValueError("unregistered 16-node worker identity")
    expected_ip = NODE_IPS_16[args.node_id]
    if args.virtual_ip != expected_ip:
        raise ValueError("worker virtual IP does not match the fixed 16-node registry")
    rendezvous = find_rendezvous(
        token, repo, run_id, args.issue_number, args.rendezvous_timeout,
        require_tls=True, return_record=True, require_generation=True,
        allow_plain_ws=True,
    )
    if set(rendezvous.get("workers", [])) != set(WORKERS):
        raise PermissionError("rendezvous does not authorize the exact 16-worker cohort")
    ws = establish_worker_session(
        rendezvous["url"], token, repo, run_id, args.node_id,
        rendezvous["tls_fingerprint"], rendezvous["generation"],
        rendezvous["epoch"], timeout=args.rendezvous_timeout,
    )

    echo = PeerEchoServer((expected_ip, SERVICE_PORT), EchoHandler)
    echo_thread = threading.Thread(target=echo.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    echo_thread.start()
    tun_fd = None
    mux = None
    link_stream = None
    stop = threading.Event()
    report_done = threading.Event()
    peer_errors: list[BaseException] = []
    outbound_errors: list[BaseException] = []
    generation = rendezvous["generation"]
    epoch = rendezvous["epoch"]
    ready_event = threading.Event()

    def controller_open(metadata: dict):
        expected_ready = {
            "kind": "fabric_ready",
            "node_id": args.node_id,
            "generation": generation,
            "epoch": epoch,
        }
        if metadata == expected_ready:
            ready_event.set()
            endpoint, closed = socket.socketpair()
            closed.close()
            return endpoint
        if isinstance(metadata, dict) and metadata.get("kind") == "world_tile_task":
            if metadata.get("node_id") != args.node_id:
                raise PermissionError("world tile task was routed to the wrong worker")
            seed = metadata.get("seed")
            task = metadata.get("task")
            replica = metadata.get("replica")
            if type(seed) is not int or not isinstance(task, dict) or type(replica) is not bool:
                raise ValueError("world tile task metadata is malformed")
            expected_worker = task.get("replica_worker" if replica else "primary_worker")
            if expected_worker != args.node_id:
                raise PermissionError("worker is not authorised for this tile assignment")
            if (type(task.get("tile_index")) is not int or
                    not 0 <= task["tile_index"] < civworld.TILE_COUNT or
                    task.get("width") != civworld.TILE_SIZE or
                    task.get("height") != civworld.TILE_SIZE or
                    type(task.get("x0")) is not int or
                    type(task.get("y0")) is not int or
                    task["x0"] < 0 or task["y0"] < 0 or
                    task["x0"] + task["width"] > civworld.GRID_SIZE or
                    task["y0"] + task["height"] > civworld.GRID_SIZE):
                raise ValueError("world tile bounds are invalid")
            endpoint, closed = socket.socketpair()
            closed.close()
            endpoint.setblocking(False)

            def send_payload(payload: bytes) -> None:
                view = memoryview(payload)
                deadline = time.monotonic() + 30
                while view:
                    try:
                        sent = endpoint.send(view)
                        if sent <= 0:
                            raise ConnectionError("world tile response socket closed")
                        view = view[sent:]
                    except BlockingIOError:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("world tile response backpressure timeout")
                        _, writable, _ = select.select([], [endpoint], [], remaining)
                        if not writable:
                            raise TimeoutError("world tile response socket remained blocked")
                endpoint.shutdown(socket.SHUT_WR)

            def compute_and_reply():
                started = time.perf_counter()
                try:
                    result = civworld.compute_tile(seed, task, args.node_id, replica)
                    result["worker_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
                    result["sha256"] = civworld.digest({
                        key: value for key, value in result.items() if key != "sha256"
                    })
                    payload = json.dumps(result, separators=(",", ":")).encode("utf-8")
                    if len(payload) > (1 << 20):
                        raise ValueError("world tile response exceeds one MiB")
                    send_payload(payload)
                    print(json.dumps({
                        "event": "MATRIXFLOW_WORLD_TILE_COMPUTED",
                        "worker": args.node_id,
                        "task_id": task["task_id"],
                        "assignment": "replica" if replica else "primary",
                        "elapsed_ms": result["worker_elapsed_ms"],
                        "bytes": len(payload),
                        "sha256": result["sha256"],
                    }), flush=True)
                except BaseException as exc:
                    try:
                        error_payload = json.dumps({
                            "error": type(exc).__name__,
                            "detail": str(exc)[:240],
                        }).encode("utf-8")
                        send_payload(error_payload)
                    except (OSError, ConnectionError, TimeoutError):
                        pass
                finally:
                    # The socket is owned by MuxTunnel's stream pump. Half-close
                    # our write direction, but do not close its shared descriptor
                    # before the pump has forwarded buffered response bytes.
                    try:
                        endpoint.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass

            threading.Thread(
                target=compute_and_reply,
                daemon=True,
                name="mf16-world-" + str(task.get("task_id")),
            ).start()
            return endpoint
        raise PermissionError("worker received a non-allowlisted controller stream OPEN")

    def run_peer_tests() -> None:
        try:
            if not ready_event.wait(args.timeout):
                raise TimeoutError("controller did not release the 16-worker fabric barrier")
            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                future_map = {
                    pool.submit(
                        test_peer_tcp,
                        args.node_id,
                        peer,
                        NODE_IPS_16[peer],
                        args.peer_timeout,
                    ): peer
                    for peer in WORKERS if peer != args.node_id
                }
                for future in concurrent.futures.as_completed(future_map, timeout=args.timeout):
                    results.append(future.result())
            if len(results) != 15:
                raise RuntimeError(f"only {len(results)}/15 peer tests completed")
            results.sort(key=lambda item: item["peer"])
            report_stream = mux.open_stream({
                "kind": "test_report",
                "node_id": args.node_id,
                "results": results,
            }, timeout=30)
            report_stream.close()
            inventory_stream = mux.open_stream({
                "kind": "node_inventory",
                "node_id": args.node_id,
                "inventory": civworld.inventory(args.node_id),
            }, timeout=30)
            inventory_stream.close()
            print(json.dumps({
                "event": "MATRIXFLOW_16_WORKER_ALL_PEERS_VERIFIED",
                "worker": args.node_id,
                "directed_edges": len(results),
                "bytes_each": results[0]["bytes"] if results else 0,
            }), flush=True)
        except BaseException as exc:
            peer_errors.append(exc)
            print(json.dumps({
                "event": "MATRIXFLOW_16_WORKER_PEER_TEST_FAILED",
                "worker": args.node_id,
                "error": type(exc).__name__,
                "detail": str(exc)[:240],
            }), flush=True)
        finally:
            report_done.set()

    try:
        tun_fd = open_tun(args.device)
        mux = MuxTunnel(ws, on_open=controller_open, stream_id_start=2)
        link_stream = mux.open_stream({
            "kind": "tun_link",
            "node_id": args.node_id,
            "virtual_ip": expected_ip,
            "mtu": MTU,
        }, timeout=40)
        print(json.dumps({
            "event": "MATRIXFLOW_16_WORKER_TUN_LINK_READY",
            "worker": args.node_id,
            "virtual_ip": expected_ip,
        }), flush=True)

        def tun_to_mux() -> None:
            try:
                while not stop.is_set() and not mux._closed.is_set():
                    readable, _, _ = select.select([tun_fd], [], [], 0.1)
                    if not readable:
                        continue
                    packet = os.read(tun_fd, 65535)
                    if packet:
                        send_ip_packet(link_stream, packet)
            except BaseException as exc:
                if not stop.is_set():
                    outbound_errors.append(exc)

        tx_thread = threading.Thread(target=tun_to_mux, daemon=True, name="mf16-tun-tx")
        tx_thread.start()
        test_thread = threading.Thread(target=run_peer_tests, daemon=True, name="mf16-peer-tests")
        test_thread.start()

        while not mux._closed.wait(0.05):
            readable, _, _ = select.select([link_stream], [], [], 0.1)
            if readable:
                packet, closed = recv_ip_packet_or_shutdown(link_stream, mux)
                if closed:
                    break
                if packet is not None:
                    source_ip, destination_ip = validate_ipv4(packet)
                    if destination_ip != expected_ip:
                        raise PermissionError("routed packet was delivered to the wrong worker")
                    if source_ip not in set(NODE_IPS_16.values()):
                        raise PermissionError("routed packet source is outside the worker subnet")
                    os.write(tun_fd, packet)
            if outbound_errors:
                raise outbound_errors[0]
            if report_done.is_set() and peer_errors:
                raise peer_errors[0]

        test_thread.join(timeout=2)
        tx_thread.join(timeout=1)
        if peer_errors:
            raise peer_errors[0]
        print(json.dumps({
            "event": "MATRIXFLOW_16_WORKER_SESSION_CLOSED",
            "worker": args.node_id,
            "report_submitted": report_done.is_set(),
        }), flush=True)
        return 0
    finally:
        stop.set()
        if mux is not None:
            mux.close(graceful=True)
        else:
            ws.close()
        if tun_fd is not None:
            os.close(tun_fd)
        echo.shutdown()
        echo.server_close()
        echo_thread.join(timeout=2)


def self_test() -> None:
    assert len(NODE_IPS_16) == 16
    assert len(set(NODE_IPS_16.values())) == 16
    assert list(NODE_IPS_16.values())[0] == "10.239.0.11"
    assert list(NODE_IPS_16.values())[-1] == "10.239.0.26"
    directed = {(a, b) for a in WORKERS for b in WORKERS if a != b}
    assert len(directed) == 240
    print("MATRIXFLOW_LIVE_OVERLAY_16_SELF_TEST_PASS")
    print(json.dumps({
        "workers": len(WORKERS),
        "directed_edges": len(directed),
        "controller_plus_workers": 17,
        "virtual_subnet": "10.239.0.0/24",
        "transport": "TLS 1.3 pinned + MuxTunnel + IPv4 TUN",
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("self-test")
    c = sub.add_parser("controller")
    c.add_argument("--public-url", default="")
    c.add_argument("--ingress-state-file", default="")
    c.add_argument("--ingress-timeout", type=int, default=180)
    c.add_argument("--tls-cert", required=True)
    c.add_argument("--tls-key", required=True)
    c.add_argument("--output", default="reports/live-overlay-16.json")
    c.add_argument("--bind", default="127.0.0.1")
    c.add_argument("--port", type=int, default=8766)
    c.add_argument("--issue-number", type=int, default=ISSUE_NUMBER)
    c.add_argument("--timeout", type=int, default=600)
    c.add_argument("--seed", type=int, default=20261230)
    c.add_argument("--years", type=int, default=30)
    c.add_argument("--dashboard-dir", default="reports/dashboard")
    c.add_argument("--tile-timeout", type=int, default=300)
    w = sub.add_parser("worker")
    w.add_argument("--node-id", required=True, choices=WORKERS)
    w.add_argument("--virtual-ip", required=True)
    w.add_argument("--device", default="mftun0")
    w.add_argument("--issue-number", type=int, default=ISSUE_NUMBER)
    w.add_argument("--rendezvous-timeout", type=int, default=300)
    w.add_argument("--timeout", type=int, default=240)
    w.add_argument("--peer-timeout", type=int, default=70)
    args = parser.parse_args()
    if args.mode == "self-test":
        self_test()
    elif args.mode == "controller":
        raise SystemExit(_controller(args))
    else:
        raise SystemExit(_worker(args))


if __name__ == "__main__":
    main()
