import asyncio
import json
import queue
import unittest

import websockets

from matrixflow_daisy_ros2.relay_client import MatrixFlowRelayClient


class RelayClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_handshake_frame_and_scene_response(self):
        seen = {}

        async def handler(websocket):
            hello = json.loads(await websocket.recv())
            seen["hello"] = hello
            await websocket.send(json.dumps({
                "type": "registered", "role": "agent", "session_id": hello["session_id"]
            }))
            status = json.loads(await websocket.recv())
            seen["status"] = status
            frame = json.loads(await websocket.recv())
            seen["frame"] = frame
            await websocket.send(json.dumps({
                "type": "scene_result",
                "payload": {
                    "frame_id": frame["frame_id"],
                    "object_count": 1,
                    "objects": [{"track_id": "obj_000001"}],
                },
            }))
            # Keep the socket open until the client consumes the result and stops.
            await asyncio.sleep(1.0)

        server = await websockets.serve(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        client = MatrixFlowRelayClient(
            f"ws://127.0.0.1:{port}/local-test", "session-ros-test"
        )
        client.submit_frame({
            "type": "frame",
            "protocol": 1,
            "frame_id": 17,
            "session_id": "session-ros-test",
            "trace_id": "session-ros-test:17",
            "source_window": "ROS2:/camera/image",
            "source_size": [320, 240],
            "goal": "Observe only.",
            "image": "an-encoded-image-payload",
        })

        run_task = asyncio.create_task(client._run())
        scene_received = False
        deadline = asyncio.get_running_loop().time() + 5.0
        try:
            while asyncio.get_running_loop().time() < deadline:
                for event in client.pop_events():
                    if event.get("type") == "scene_result":
                        scene_received = True
                if scene_received:
                    break
                await asyncio.sleep(0.02)
            self.assertTrue(scene_received, "ROS bridge did not receive the correlated scene result")
            self.assertEqual(seen["hello"]["role"], "agent")
            self.assertEqual(seen["hello"]["protocol"], 1)
            self.assertEqual(seen["status"]["type"], "status_request")
            self.assertEqual(seen["frame"]["frame_id"], 17)
        finally:
            client._stop.set()
            try:
                await asyncio.wait_for(run_task, timeout=3.0)
            finally:
                server.close()
                await server.wait_closed()

    def test_bounded_queue_drops_oldest_frame(self):
        client = MatrixFlowRelayClient("ws://127.0.0.1:8765/local", "queue-test")
        client.submit_frame({"frame_id": 1})
        client.submit_frame({"frame_id": 2})
        client.submit_frame({"frame_id": 3})
        self.assertEqual(client.dropped_frames, 1)
        self.assertEqual(client._frames.get_nowait()["frame_id"], 2)
        self.assertEqual(client._frames.get_nowait()["frame_id"], 3)
        with self.assertRaises(queue.Empty):
            client._frames.get_nowait()


if __name__ == "__main__":
    unittest.main()
