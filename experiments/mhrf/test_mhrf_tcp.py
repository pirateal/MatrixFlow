#!/usr/bin/env python3
import socket, threading, unittest
from mhrf_tcp_worker import recv_frame, send_frame, run_server

class TCPFrameTests(unittest.TestCase):
    def test_framed_echo(self):
        srv,stop=run_server("127.0.0.1",0); port=srv.getsockname()[1]
        try:
            with socket.create_connection(("127.0.0.1",port),timeout=3) as c:
                c.settimeout(3); payload=b"MatrixFlow"*100
                send_frame(c,payload); self.assertEqual(recv_frame(c),payload)
        finally: srv.close()
    def test_multiple_frames_same_stream(self):
        srv,stop=run_server("127.0.0.1",0); port=srv.getsockname()[1]
        try:
            with socket.create_connection(("127.0.0.1",port),timeout=3) as c:
                for payload in (b"a",b"bb",bytes(range(256))):
                    send_frame(c,payload); self.assertEqual(recv_frame(c),payload)
        finally: srv.close()
if __name__=="__main__": unittest.main()
