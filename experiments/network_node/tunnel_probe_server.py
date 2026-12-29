#!/usr/bin/env python3
"""Small HTTPS endpoint for tunnel qualification; contains no control-plane API."""
import argparse
import hashlib
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAYLOAD = bytes((index * 37 + 11) & 0xFF for index in range(1024 * 1024))
PAYLOAD_SHA256 = hashlib.sha256(PAYLOAD).hexdigest()
HEALTH_BODY = b"MATRIXFLOW_TUNNEL_PROBE_V1"


class Handler(BaseHTTPRequestHandler):
    server_version = "MatrixFlowTunnelProbe/1"

    def do_GET(self):
        if self.path == "/health":
            body = HEALTH_BODY
            content_type = "text/plain"
        elif self.path == "/payload.bin":
            body = PAYLOAD
            content_type = "application/octet-stream"
        else:
            body = b"not found"
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-MatrixFlow-SHA256", hashlib.sha256(body).hexdigest())
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # Deliberately omit request query strings and headers from logs.
        print("TUNNEL_PROBE " + (fmt % args).split("?", 1)[0], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(args.cert, args.key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    print("TUNNEL_PROBE_READY " + args.host + ":" + str(args.port) +
          " payload_sha256=" + PAYLOAD_SHA256, flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
