import socket
import struct
import threading
import unittest

from mf_tcp_protocol import Frame, HELLO, recv_frame, send_frame
from mf_cuda_worker import (
    CUDA_ERROR, CUDA_RESULT, CUDA_STOP, CUDA_TASK,
    _pack, _unpack, _validate_gemm, serve_connection,
)


def fake_matmul(meta, payload):
    m, k, n, a_raw, b_raw = _validate_gemm(meta, payload)
    a = struct.unpack("<" + "f" * (m * k), a_raw)
    b = struct.unpack("<" + "f" * (k * n), b_raw)
    out = []
    for row in range(m):
        for col in range(n):
            out.append(sum(a[row * k + inner] * b[inner * n + col] for inner in range(k)))
    return struct.pack("<" + "f" * len(out), *out), {
        "status": "ok", "operation": "matmul_f32", "shape": [m, n],
        "device": "test-fake",
    }


class RemoteCudaTileTests(unittest.TestCase):
    def test_gemm_shape_and_payload_validation(self):
        meta = {"operation": "matmul_f32", "m": 2, "k": 2, "n": 2}
        payload = struct.pack("<4f", 1, 2, 3, 4) + struct.pack("<4f", 5, 6, 7, 8)
        self.assertEqual(_validate_gemm(meta, payload)[:3], (2, 2, 2))
        with self.assertRaises(ValueError):
            _validate_gemm(meta, payload[:-1])

    def test_framed_remote_gemm_and_stop(self):
        client, worker = socket.socketpair()
        errors = []

        def run_worker():
            try:
                serve_connection(worker, "test-token", fake_matmul)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=run_worker, daemon=True)
        thread.start()
        try:
            send_frame(client, Frame(HELLO, 1, 0, b"MF_CUDA_TILE_V1:test-token"))
            hello = recv_frame(client)
            self.assertEqual(hello.payload, b"MF_CUDA_TILE_READY")

            a = struct.pack("<4f", 1, 2, 3, 4)
            b = struct.pack("<4f", 5, 6, 7, 8)
            meta = {"operation": "matmul_f32", "m": 2, "k": 2, "n": 2, "sequence": 77}
            send_frame(client, Frame(CUDA_TASK, 1, 77, _pack(meta, a + b)))
            result = recv_frame(client)
            self.assertEqual(result.frame_type, CUDA_RESULT)
            result_meta, output = _unpack(result.payload)
            self.assertEqual(result_meta["shape"], [2, 2])
            self.assertEqual(struct.unpack("<4f", output), (19.0, 22.0, 43.0, 50.0))

            send_frame(client, Frame(CUDA_STOP, 1, 78, b""))
            stopped = recv_frame(client)
            self.assertEqual(stopped.frame_type, CUDA_STOP)
            self.assertEqual(stopped.payload, b"STOPPED")
        finally:
            client.close()
            worker.close()
            thread.join(timeout=2)
        self.assertFalse(errors, errors)
        self.assertFalse(thread.is_alive())

    def test_bad_token_is_rejected(self):
        client, worker = socket.socketpair()
        errors = []

        def run_worker():
            try:
                serve_connection(worker, "expected", fake_matmul)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=run_worker, daemon=True)
        thread.start()
        try:
            send_frame(client, Frame(HELLO, 1, 0, b"MF_CUDA_TILE_V1:wrong"))
            thread.join(timeout=2)
            self.assertTrue(errors)
            self.assertIn("authentication failed", str(errors[0]))
        finally:
            client.close()
            worker.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
