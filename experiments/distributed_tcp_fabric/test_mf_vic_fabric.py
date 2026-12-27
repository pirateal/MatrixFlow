import socket
import threading
import unittest

from mf_tcp_protocol import generate_fp4_pattern_into
from mf_vic_fabric import RemoteTile, execute_parallel_xor
from mf_vic_remote import serve_connection


class MultiTileFabricTests(unittest.TestCase):
    def test_two_persistent_localhost_tcp_tiles_execute_parallel_branches(self):
        listeners = []
        server_threads = []
        server_errors = []
        tiles = []
        try:
            for peer_id in (2, 3):
                listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                listeners.append(listener)

                def accept_and_serve(sock=listener, ident=peer_id):
                    try:
                        conn, _ = sock.accept()
                        with conn:
                            serve_connection(conn, peer_id=ident)
                    except BaseException as exc:
                        server_errors.append(exc)

                thread = threading.Thread(target=accept_and_serve, daemon=True)
                thread.start()
                server_threads.append(thread)

            for peer_id, listener in zip((2, 3), listeners):
                tiles.append(RemoteTile.connect("127.0.0.1", listener.getsockname()[1], peer_id))

            count = 4097
            packed = bytearray((count + 1) // 2)
            generate_fp4_pattern_into(packed, count, seed=71)
            combined, metrics = execute_parallel_xor(tiles, bytes(packed), count, 900)
            self.assertEqual(metrics["tile_count"], 2)
            self.assertEqual(metrics["branch_sequences"], [900, 901])
            self.assertEqual(len(combined), len(packed))

            expected = bytearray(len(packed))
            for peer_id, sequence in ((2, 900), (3, 901)):
                branch = bytearray(len(packed))
                for index in range(count):
                    source = (packed[index // 2] >> (4 if index % 2 == 0 else 0)) & 15
                    value = (source * source + 3 * source + peer_id + sequence) & 15
                    if index % 2 == 0:
                        branch[index // 2] |= value << 4
                    else:
                        branch[index // 2] |= value
                for index, value in enumerate(branch):
                    expected[index] ^= value
            self.assertEqual(combined, bytes(expected))
        finally:
            for tile in tiles:
                try:
                    tile.close()
                except Exception:
                    pass
            for listener in listeners:
                listener.close()
            for thread in server_threads:
                thread.join(timeout=3)
        self.assertFalse(server_errors, server_errors)
        self.assertTrue(all(not thread.is_alive() for thread in server_threads))


if __name__ == "__main__":
    unittest.main()
