"""Local integration tests for the MatrixFlow embodied relay.

Uses only synthetic frames and local loopback sockets. No live game client,
external tunnel, model download, or credential is required.
"""
import asyncio
import importlib
import json
import os
import sys
import unittest
from pathlib import Path

import websockets

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MF_EI_PATH", "test-session-path")
os.environ.setdefault("GITHUB_RUN_ID", "local-test-run")
os.environ.setdefault(
    "GITHUB_WORKFLOW_REF",
    "pirateal/MatrixFlow/.github/workflows/matrixflow-embodied-live-url-auth.yml@refs/heads/embodied-live-url-auth",
)
import relay_path as relay


class RelayIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        relay.CLIENTS.clear()
        relay.READY.clear()
        relay.READY_META.clear()
        relay.LAST_SEEN.clear()
        relay.PENDING.clear()
        relay.METRICS.update(frames_received=0, frames_completed=0, frames_failed=0)
        relay.verify_worker_identity = lambda token, role: True
        self.server = await websockets.serve(
            relay.handler, "127.0.0.1", 0, max_size=20 * 1024 * 1024,
            ping_interval=None, compression=None,
        )
        self.port = self.server.sockets[0].getsockname()[1]
        self.connections = []
        self.agent = await self.connect_role("agent")

    async def asyncTearDown(self):
        for ws in reversed(self.connections):
            if not ws.closed:
                await ws.close()
        self.server.close()
        await self.server.wait_closed()
        relay.CLIENTS.clear()
        relay.READY.clear()
        relay.READY_META.clear()
        relay.PENDING.clear()

    async def connect_role(self, role):
        ws = await websockets.connect(
            f"ws://127.0.0.1:{self.port}/" + os.environ["MF_EI_PATH"],
            ping_interval=None, compression=None,
        )
        self.connections.append(ws)
        hello = {"type": "hello", "protocol": 1, "role": role}
        if role != "agent":
            hello["identity_token"] = "synthetic-test-token"
        await ws.send(json.dumps(hello))
        response = json.loads(await asyncio.wait_for(ws.recv(), 2))
        self.assertEqual(response["type"], "registered")
        self.assertEqual(response["role"], role)
        return ws

    async def make_worker_ready(self, role):
        ws = await self.connect_role(role)
        await ws.send(json.dumps({
            "type": "ready", "protocol": 1, "role": role,
            "model": "synthetic-test-worker",
            "capabilities": ["synthetic-frame-processing"],
        }))
        await asyncio.sleep(0.03)
        return ws

    async def receive_type(self, ws, wanted, timeout=2):
        async def receive():
            while True:
                item = json.loads(await ws.recv())
                if item.get("type") == wanted:
                    return item
        return await asyncio.wait_for(receive(), timeout)

    async def test_synthetic_frame_completes_full_pipeline(self):
        vision = await self.make_worker_ready("vision")
        spatial = await self.make_worker_ready("spatial")
        await self.agent.send(json.dumps({
            "type": "frame", "frame_id": "smoke-001",
            "image": "c3ludGhldGljLWZyYW1l", "goal": "synthetic qualification",
        }))
        frame = json.loads(await asyncio.wait_for(vision.recv(), 2))
        self.assertEqual(frame["type"], "frame")
        self.assertEqual(frame["frame_id"], "smoke-001")
        await vision.send(json.dumps({"type": "frame_received", "frame_id": "smoke-001"}))
        accepted = await self.receive_type(self.agent, "frame_accepted")
        self.assertEqual(accepted["frame_id"], "smoke-001")
        await vision.send(json.dumps({
            "type": "detections",
            "payload": {"frame_id": "smoke-001", "width": 640, "height": 480, "detections": []},
        }))
        detection = json.loads(await asyncio.wait_for(spatial.recv(), 2))
        self.assertEqual(detection["type"], "detections")
        await spatial.send(json.dumps({
            "type": "scene_result",
            "payload": {"frame_id": "smoke-001", "object_count": 0, "objects": []},
        }))
        result = await self.receive_type(self.agent, "scene_result")
        self.assertEqual(result["payload"]["frame_id"], "smoke-001")
        self.assertGreaterEqual(result["payload"]["pipeline_ms"], 0)
        self.assertEqual(relay.METRICS["frames_received"], 1)
        self.assertEqual(relay.METRICS["frames_completed"], 1)
        self.assertNotIn("smoke-001", relay.PENDING)

    async def test_duplicate_frame_id_is_rejected(self):
        vision = await self.make_worker_ready("vision")
        message = {"type": "frame", "frame_id": "duplicate-1", "image": "eA=="}
        await self.agent.send(json.dumps(message))
        await asyncio.wait_for(vision.recv(), 2)
        await self.agent.send(json.dumps(message))
        error = await self.receive_type(self.agent, "delivery_error")
        self.assertEqual(error["reason"], "duplicate_frame_id")
        self.assertEqual(len(relay.PENDING), 1)

    async def test_pending_frame_limit_applies_backpressure(self):
        vision = await self.make_worker_ready("vision")
        for index in range(relay.MAX_PENDING + 2):
            await self.agent.send(json.dumps({
                "type": "frame", "frame_id": f"load-{index}", "image": "eA==",
            }))
        await asyncio.sleep(0.1)
        self.assertEqual(len(relay.PENDING), relay.MAX_PENDING)
        errors = []
        while True:
            try:
                item = json.loads(await asyncio.wait_for(self.agent.recv(), 0.15))
            except asyncio.TimeoutError:
                break
            if item.get("type") == "delivery_error":
                errors.append(item)
        self.assertEqual(sum(e.get("reason") == "backpressure" for e in errors), 2)
        self.assertFalse(vision.closed)

    async def test_late_spatial_result_is_ignored_after_timeout(self):
        await self.make_worker_ready("vision")
        await self.make_worker_ready("spatial")
        await self.agent.send(json.dumps({
            "type": "frame", "frame_id": "expired-1", "image": "eA==",
        }))
        await asyncio.sleep(0.05)
        await relay.fail_frame("expired-1", "spatial", "test_timeout")
        self.assertNotIn("expired-1", relay.PENDING)
        self.assertEqual(relay.METRICS["frames_failed"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
