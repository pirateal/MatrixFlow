#!/usr/bin/env python3
"""Expose a local TCP port that carries SSH through the MatrixFlow HTTPS tunnel.

Run this on the same computer as PuTTY. PuTTY connects to 127.0.0.1:2222;
this client transports the encrypted SSH byte stream over TLS WebSocket.
"""
from __future__ import annotations

import argparse
import getpass
import os
import socket
import socketserver
import sys
import threading
from urllib.parse import urlsplit, urlunsplit

try:
    import websocket
    from websocket import ABNF
except ImportError:
    raise SystemExit(
        "Missing dependency. Install it with: py -3 -m pip install websocket-client"
    )


def build_websocket_url(base_url: str) -> str:
    parsed = urlsplit(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Use the desktop base URL, e.g. https://name.trycloudflare.com")
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunsplit((scheme, parsed.netloc, "/ssh/", "", ""))


class BridgeHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        server = self.server
        try:
            ws = websocket.create_connection(
                server.websocket_url,
                timeout=20,
                header=[f"Authorization: Bearer {server.token}"],
                enable_multithread=True,
                suppress_origin=True,
            )
            ws.settimeout(None)
        except Exception as exc:
            print(f"[bridge] WebSocket connection failed: {exc}", flush=True)
            return

        stop = threading.Event()

        def websocket_to_putty() -> None:
            try:
                while not stop.is_set():
                    payload = ws.recv()
                    if payload is None:
                        break
                    if isinstance(payload, str):
                        payload = payload.encode("utf-8")
                    self.request.sendall(payload)
            except (OSError, websocket.WebSocketException):
                pass
            finally:
                stop.set()
                try:
                    self.request.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        receiver = threading.Thread(target=websocket_to_putty, daemon=True)
        receiver.start()
        try:
            while not stop.is_set():
                payload = self.request.recv(32768)
                if not payload:
                    break
                ws.send(payload, opcode=ABNF.OPCODE_BINARY)
        except (OSError, websocket.WebSocketException):
            pass
        finally:
            stop.set()
            try:
                ws.close()
            except Exception:
                pass
            receiver.join(timeout=2)


class BridgeServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False

    def __init__(self, address: tuple[str, int], websocket_url: str, token: str):
        self.websocket_url = websocket_url
        self.token = token
        super().__init__(address, BridgeHandler)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bridge PuTTY's local SSH connection through a MatrixFlow Quick Tunnel."
    )
    parser.add_argument("--url", required=True, help="Base desktop URL from the Actions summary")
    parser.add_argument("--listen", default="127.0.0.1:2222", help="Local bind address (default 127.0.0.1:2222)")
    parser.add_argument("--token", help="Bridge ticket; omitted means prompt securely")
    args = parser.parse_args()

    try:
        websocket_url = build_websocket_url(args.url)
        host, port_text = args.listen.rsplit(":", 1)
        port = int(port_text)
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("For safety, the local listener must stay on loopback.")
        if not 1 <= port <= 65535:
            raise ValueError("Local port must be between 1 and 65535.")
    except ValueError as exc:
        parser.error(str(exc))

    token = args.token or os.environ.get("MATRIXFLOW_SSH_BRIDGE_TOKEN") or getpass.getpass("MatrixFlow SSH bridge ticket: ")
    if len(token) < 32:
        parser.error("The bridge ticket looks too short.")

    server = BridgeServer((host, port), websocket_url, token)
    print(f"MatrixFlow SSH bridge ready: {host}:{port}", flush=True)
    print("Now configure PuTTY to connect to host 127.0.0.1, port 2222, SSH.", flush=True)
    print("Keep this window open while using PuTTY. Press Ctrl+C to disconnect.", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopping MatrixFlow SSH bridge.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
