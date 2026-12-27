#!/usr/bin/env python3
"""Four-worker Conway Life using MatrixFlow's authenticated MFC1 relay.

Each process owns one 64x64 quadrant of a 128x128 toroidal world. Workers
exchange only their one-cell halo source data (the perimeter of each tile)
once per generation. The scalar full-world engine is used as a correctness
oracle on each runner; it is not part of the distributed data path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any

from agent import NetworkAgent

WORLD_W = 128
WORLD_H = 128
TILE_W = WORLD_W // 2
TILE_H = WORLD_H // 2
ROLES = ("a", "b", "c", "d")
ROLE_ORIGIN = {
    "a": (0, 0),
    "b": (TILE_W, 0),
    "c": (0, TILE_H),
    "d": (TILE_W, TILE_H),
}
ROLE_ID = {role: f"worker-{role}" for role in ROLES}
CONTENT_TYPE = "application/vnd.matrixflow.conway-halo+json"
PROTOCOL = "MF-CONWAY-HALO-v1"


def neighbours(role: str) -> tuple[str, ...]:
    return tuple(other for other in ROLES if other != role)


def world_for_scenario(scenario: str) -> list[list[int]]:
    world = [[0 for _ in range(WORLD_W)] for _ in range(WORLD_H)]
    patterns = {
        "vertical-seam-glider": [(63, 30), (64, 31), (62, 32), (63, 32), (64, 32)],
        "horizontal-seam-glider": [(30, 63), (31, 64), (29, 65), (30, 65), (31, 65)],
        "four-way-corner-glider": [(63, 62), (64, 63), (62, 64), (63, 64), (64, 64)],
    }
    if scenario in patterns:
        for x, y in patterns[scenario]:
            world[y][x] = 1
        return world

    if scenario in ("sparse-seeded", "dense-seeded"):
        seed = 0x4D46504
        threshold = 2 if scenario == "sparse-seeded" else 50
        for y in range(WORLD_H):
            for x in range(WORLD_W):
                value = (x + WORLD_W * y + seed) & 0xFFFFFFFF
                value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
                value = ((value ^ (value >> 15)) * 0x846CA68B) & 0xFFFFFFFF
                value ^= value >> 16
                world[y][x] = int(value % 100 < threshold)
        return world

    if scenario == "stable-and-oscillating":
        # A block (still life) and a blinker (period two), both away from seams.
        for x, y in ((20, 20), (21, 20), (20, 21), (21, 21)):
            world[y][x] = 1
        for x, y in ((90, 88), (90, 89), (90, 90)):
            world[y][x] = 1
        return world

    raise ValueError(f"unknown scenario: {scenario}")


def scalar_step(world: list[list[int]]) -> list[list[int]]:
    height = len(world)
    width = len(world[0])
    next_world = [[0 for _ in range(width)] for _ in range(height)]
    for y in range(height):
        ym, yp = (y - 1) % height, (y + 1) % height
        for x in range(width):
            xm, xp = (x - 1) % width, (x + 1) % width
            count = (
                world[ym][xm] + world[ym][x] + world[ym][xp]
                + world[y][xm] + world[y][xp]
                + world[yp][xm] + world[yp][x] + world[yp][xp]
            )
            alive = world[y][x]
            next_world[y][x] = int(count == 3 or (alive == 1 and count == 2))
    return next_world


def extract_tile(world: list[list[int]], role: str) -> list[int]:
    x0, y0 = ROLE_ORIGIN[role]
    return [
        world[y0 + y][x0 + x]
        for y in range(TILE_H)
        for x in range(TILE_W)
    ]


def perimeter_payload(tile: list[int], role: str, scenario: str, generation: int) -> bytes:
    x0, y0 = ROLE_ORIGIN[role]
    entries: list[list[int]] = []
    for y in range(TILE_H):
        for x in range(TILE_W):
            if x == 0 or x == TILE_W - 1 or y == 0 or y == TILE_H - 1:
                entries.append([x0 + x, y0 + y, tile[y * TILE_W + x]])
    message = {
        "protocol": PROTOCOL,
        "kind": "halo",
        "sender": role,
        "scenario": scenario,
        "generation": generation,
        "world": [WORLD_W, WORLD_H],
        "tile": [TILE_W, TILE_H],
        "entries": entries,
    }
    return json.dumps(message, separators=(",", ":"), sort_keys=True).encode("utf-8")


def parse_halo(payload: bytes, expected_sender: str, scenario: str, generation: int) -> dict[tuple[int, int], int]:
    try:
        message = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("invalid Conway halo JSON") from exc
    if message.get("protocol") != PROTOCOL or message.get("kind") != "halo":
        raise RuntimeError("unsupported Conway halo message")
    if message.get("sender") != expected_sender:
        raise RuntimeError("halo sender does not match authenticated MFC sender")
    if message.get("scenario") != scenario or message.get("generation") != generation:
        raise RuntimeError(
            f"stale/out-of-order halo: got {message.get('scenario')} generation "
            f"{message.get('generation')}, expected {scenario} generation {generation}"
        )
    if message.get("world") != [WORLD_W, WORLD_H] or message.get("tile") != [TILE_W, TILE_H]:
        raise RuntimeError("halo geometry mismatch")
    entries = message.get("entries")
    if not isinstance(entries, list):
        raise RuntimeError("halo entries must be a list")
    result: dict[tuple[int, int], int] = {}
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 3:
            raise RuntimeError("malformed halo entry")
        x, y, value = entry
        if not all(isinstance(v, int) for v in entry) or value not in (0, 1):
            raise RuntimeError("halo entry must contain integer coordinates and a binary value")
        if not (0 <= x < WORLD_W and 0 <= y < WORLD_H):
            raise RuntimeError("halo coordinate outside global world")
        if (x, y) in result:
            raise RuntimeError("duplicate halo coordinate")
        result[(x, y)] = value
    if len(result) != (TILE_W * TILE_H - (TILE_W - 2) * (TILE_H - 2)):
        raise RuntimeError("halo perimeter does not contain the expected number of cells")
    return result


def update_local_tile(
    current: list[int],
    role: str,
    remote: dict[tuple[int, int], int],
) -> list[int]:
    x0, y0 = ROLE_ORIGIN[role]
    next_tile = [0] * (TILE_W * TILE_H)
    for y in range(TILE_H):
        gy = y0 + y
        for x in range(TILE_W):
            gx = x0 + x
            count = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = (gx + dx) % WORLD_W
                    ny = (gy + dy) % WORLD_H
                    if x0 <= nx < x0 + TILE_W and y0 <= ny < y0 + TILE_H:
                        value = current[(ny - y0) * TILE_W + (nx - x0)]
                    else:
                        try:
                            value = remote[(nx, ny)]
                        except KeyError as exc:
                            raise RuntimeError(f"missing halo cell ({nx},{ny}) for worker {role}") from exc
                    count += value
            alive = current[y * TILE_W + x]
            next_tile[y * TILE_W + x] = int(count == 3 or (alive == 1 and count == 2))
    return next_tile


def local_four_worker_step(tiles: dict[str, list[int]]) -> dict[str, list[int]]:
    """In-process model of one distributed generation for local self-tests."""
    remote_by_role: dict[str, dict[tuple[int, int], int]] = {}
    for receiver in ROLES:
        remote: dict[tuple[int, int], int] = {}
        for sender in neighbours(receiver):
            payload = perimeter_payload(tiles[sender], sender, "self-test", 1)
            remote.update(parse_halo(payload, sender, "self-test", 1))
        remote_by_role[receiver] = remote
    return {
        role: update_local_tile(tiles[role], role, remote_by_role[role])
        for role in ROLES
    }


def local_self_test() -> None:
    scenarios = (
        "vertical-seam-glider",
        "horizontal-seam-glider",
        "four-way-corner-glider",
        "sparse-seeded",
        "dense-seeded",
        "stable-and-oscillating",
    )
    total_generations = 0
    for scenario in scenarios:
        reference = world_for_scenario(scenario)
        tiles = {role: extract_tile(reference, role) for role in ROLES}
        for generation in range(1, 25):
            tiles = local_four_worker_step(tiles)
            reference = scalar_step(reference)
            for role in ROLES:
                if tiles[role] != extract_tile(reference, role):
                    raise AssertionError(
                        f"{scenario}: worker {role} differs from scalar reference at generation {generation}"
                    )
            total_generations += 1
        print(f"PASS local four-way halo {scenario} generations=24", flush=True)
    # Validate malformed sender/epoch rejection and exact border size.
    demo = perimeter_payload([0] * (TILE_W * TILE_H), "a", "self-test", 1)
    parsed = parse_halo(demo, "a", "self-test", 1)
    assert len(parsed) == 4 * TILE_W - 4
    try:
        parse_halo(demo, "b", "self-test", 1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("sender validation failed")
    try:
        parse_halo(demo, "a", "self-test", 2)
    except RuntimeError:
        pass
    else:
        raise AssertionError("generation validation failed")
    print(
        json.dumps({
            "result": "CONWAY_LOCAL_FOUR_WORKER_SELFTEST_PASS",
            "scenarios": len(scenarios),
            "generations_per_scenario": 24,
            "total_worker_generations": total_generations,
            "world": [WORLD_W, WORLD_H],
            "workers": 4,
            "tile": [TILE_W, TILE_H],
            "halo_cells_per_worker_message": len(parsed),
        }, sort_keys=True),
        flush=True,
    )


def receive_three(
    agent: NetworkAgent,
    role: str,
    scenario: str,
    generation: int,
    timeout_seconds: float,
    pending_ack: str | None,
) -> tuple[dict[str, dict[tuple[int, int], int]], str | None, int]:
    expected = set(neighbours(role))
    received: dict[str, dict[tuple[int, int], int]] = {}
    bytes_received = 0
    deadline = time.monotonic() + timeout_seconds
    while set(received) != expected:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"worker {role} timed out on {scenario} generation {generation}; "
                f"received={sorted(received)} expected={sorted(expected)}"
            )
        incoming = agent.receive(
            wait_seconds=min(20.0, max(0.0, remaining)),
            acknowledge_id=pending_ack,
        )
        pending_ack = None
        if incoming is None:
            continue
        metadata, payload = incoming
        pending_ack = metadata.get("message_id")
        sender_id = metadata.get("from")
        sender = next((r for r in ROLES if ROLE_ID[r] == sender_id), None)
        if sender is None or sender not in expected:
            raise RuntimeError(f"unexpected MFC sender identity: {sender_id!r}")
        if metadata.get("content_type") != CONTENT_TYPE:
            raise RuntimeError(f"unexpected message content type from {sender_id}")
        if sender in received:
            # At-least-once replay: this exact message was already accepted.
            continue
        received[sender] = parse_halo(payload, sender, scenario, generation)
        bytes_received += len(payload)
    return received, pending_ack, bytes_received


def barrier(agent: NetworkAgent, role: str, run_tag: str, timeout_seconds: float) -> None:
    ready = json.dumps(
        {"protocol": PROTOCOL, "kind": "ready", "run_tag": run_tag, "role": role},
        separators=(",", ":"),
    ).encode()
    for peer in neighbours(role):
        agent.send(ROLE_ID[peer], ready, CONTENT_TYPE)
    expected = set(neighbours(role))
    seen: set[str] = set()
    pending_ack: str | None = None
    deadline = time.monotonic() + timeout_seconds
    while seen != expected:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"worker {role} startup barrier timed out; peers={sorted(seen)}")
        incoming = agent.receive(
            wait_seconds=min(20.0, max(0.0, remaining)),
            acknowledge_id=pending_ack,
        )
        pending_ack = None
        if incoming is None:
            continue
        metadata, payload = incoming
        pending_ack = metadata.get("message_id")
        sender_id = metadata.get("from")
        sender = next((r for r in ROLES if ROLE_ID[r] == sender_id), None)
        if sender is None or sender not in expected:
            raise RuntimeError(f"unexpected sender during startup barrier: {sender_id!r}")
        message = json.loads(payload.decode("utf-8"))
        if message.get("protocol") != PROTOCOL or message.get("kind") != "ready":
            raise RuntimeError("unexpected message during startup barrier")
        if message.get("run_tag") != run_tag or message.get("role") != sender:
            raise RuntimeError("startup barrier run/role mismatch")
        seen.add(sender)
    if pending_ack:
        agent.acknowledge(pending_ack)


def run_distributed(
    url: str,
    role: str,
    token: str,
    generations: int,
    timeout_seconds: float,
    run_tag: str,
) -> dict[str, Any]:
    if role not in ROLES:
        raise ValueError("role must be one of a, b, c, d")
    agent = NetworkAgent(url, ROLE_ID[role], token, timeout=30)
    try:
        connection = agent.connect(agent_name=f"matrixflow-conway-{role}")
        print(
            f"MFC_CONNECTED worker={role} protocol={connection.get('protocol')} "
            f"max_payload_bytes={connection.get('max_payload_bytes')}",
            flush=True,
        )
        barrier(agent, role, run_tag, timeout_seconds)
        results = []
        pending_ack: str | None = None

        scenarios = (
            "vertical-seam-glider",
            "horizontal-seam-glider",
            "four-way-corner-glider",
            "sparse-seeded",
        )
        for scenario in scenarios:
            reference = world_for_scenario(scenario)
            current = extract_tile(reference, role)
            total_send_bytes = total_receive_bytes = 0
            send_seconds = receive_seconds = compute_seconds = reference_seconds = 0.0
            for generation in range(1, generations + 1):
                payload = perimeter_payload(current, role, scenario, generation)
                send_start = time.perf_counter()
                for peer in neighbours(role):
                    agent.send(ROLE_ID[peer], payload, CONTENT_TYPE)
                    total_send_bytes += len(payload)
                send_seconds += time.perf_counter() - send_start

                recv_start = time.perf_counter()
                remote_by_peer, pending_ack, received_bytes = receive_three(
                    agent, role, scenario, generation, timeout_seconds, pending_ack
                )
                receive_seconds += time.perf_counter() - recv_start
                total_receive_bytes += received_bytes
                remote: dict[tuple[int, int], int] = {}
                for peer_values in remote_by_peer.values():
                    for coordinate, value in peer_values.items():
                        if coordinate in remote and remote[coordinate] != value:
                            raise RuntimeError(f"conflicting halo values at {coordinate}")
                        remote[coordinate] = value

                compute_start = time.perf_counter()
                next_tile = update_local_tile(current, role, remote)
                compute_seconds += time.perf_counter() - compute_start

                reference_start = time.perf_counter()
                reference = scalar_step(reference)
                expected_tile = extract_tile(reference, role)
                reference_seconds += time.perf_counter() - reference_start
                if next_tile != expected_tile:
                    mismatch = next(i for i, (a, b) in enumerate(zip(next_tile, expected_tile)) if a != b)
                    raise RuntimeError(
                        f"exactness failure worker={role} scenario={scenario} generation={generation} "
                        f"local_index={mismatch} actual={next_tile[mismatch]} expected={expected_tile[mismatch]}"
                    )
                current = next_tile

            tile_hash = hashlib.sha256(bytes(current)).hexdigest()
            world_hash = hashlib.sha256(
                bytes(cell for row in reference for cell in row)
            ).hexdigest()
            result = {
                "worker": role,
                "scenario": scenario,
                "generations": generations,
                "tile_sha256": tile_hash,
                "reference_world_sha256": world_hash,
                "sent_bytes": total_send_bytes,
                "received_bytes": total_receive_bytes,
                "messages_sent": generations * 3,
                "messages_received": generations * 3,
                "send_seconds": round(send_seconds, 6),
                "receive_seconds": round(receive_seconds, 6),
                "local_compute_seconds": round(compute_seconds, 6),
                "reference_seconds": round(reference_seconds, 6),
            }
            results.append(result)
            print("CONWAY_SCENARIO_PASS " + json.dumps(result, sort_keys=True), flush=True)

        if pending_ack:
            agent.acknowledge(pending_ack)
            pending_ack = None
        report = {
            "result": "CONWAY_DISTRIBUTED_WORKER_PASS",
            "worker": role,
            "run_tag": run_tag,
            "world": [WORLD_W, WORLD_H],
            "tile": [TILE_W, TILE_H],
            "topology": "2x2",
            "scenarios": results,
        }
        return report
    finally:
        agent.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--url")
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--run-tag", default=os.environ.get("GITHUB_RUN_ID", "local"))
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=240.0)
    args = parser.parse_args()
    if args.self_test:
        local_self_test()
        return 0
    if not args.url or not args.role:
        parser.error("--url and --role are required unless --self-test is used")
    token = os.environ.get("MFC_TOKEN", "")
    if len(token) < 24:
        parser.error("MFC_TOKEN must be a GitHub OIDC JWT")
    if not 1 <= args.generations <= 100:
        parser.error("--generations must be between 1 and 100")
    report = run_distributed(
        args.url, args.role, token, args.generations, args.timeout, args.run_tag
    )
    print("CONWAY_DISTRIBUTED_WORKER_REPORT " + json.dumps(report, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"CONWAY_DISTRIBUTED_WORKER_FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
