#!/usr/bin/env python3
"""Matrix BBS server mode that gates every POST behind a live witness lease.

Run this only after obtaining a lease from the independent witness. The lease
must be renewed by an external supervisor; restart this process with the new
epoch/token after promotion. GET requests remain available for diagnostics.
"""
from __future__ import annotations

import argparse
import os
from http.server import ThreadingHTTPServer

from bbs import BBS, Handler
from controller_fencing import ControllerLeaseGuard, ControllerLeaseRenewer
from witness_client import WitnessClient


class GuardedHandler(Handler):
    def route(self, method):
        if method == "POST":
            try:
                self.server.app.controller_guard.require()
            except PermissionError as exc:
                return self.respond(409, {"error": str(exc)})
            except RuntimeError:
                return self.respond(503, {"error": "WITNESS_UNAVAILABLE"})
        return super().route(method)


def main():
    parser = argparse.ArgumentParser(description="Matrix BBS with controller HA fencing gate")
    parser.add_argument("--db", default="matrix_bbs.sqlite3")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--witness-url", default=os.getenv("MATRIXFLOW_WITNESS_URL"))
    parser.add_argument("--controller-id", default=os.getenv("MATRIXFLOW_CONTROLLER_ID"))
    parser.add_argument("--epoch", type=int, default=int(os.getenv("MATRIXFLOW_CONTROLLER_EPOCH", "0")))
    parser.add_argument("--lease-token", default=os.getenv("MATRIXFLOW_CONTROLLER_LEASE_TOKEN"))
    parser.add_argument("--witness-secret", default=os.getenv("MATRIXFLOW_WITNESS_SECRET"))
    args = parser.parse_args()
    if not all((args.witness_url, args.controller_id, args.lease_token, args.witness_secret)) or args.epoch < 1:
        parser.error("witness URL, controller ID, epoch, lease token and witness secret are required")
    client = WitnessClient(args.witness_url, args.witness_secret)
    app = BBS(args.db)
    app.controller_guard = ControllerLeaseGuard(client, args.controller_id, args.epoch, args.lease_token)
    # Renew continuously; the request gate still validates each mutation.
    renewer = ControllerLeaseRenewer(app.controller_guard)
    renewer.start()

    class Server(ThreadingHTTPServer):
        daemon_threads = True

    http = Server((args.host, args.port), GuardedHandler)
    http.app = app
    print(f"Matrix BBS HA controller {args.controller_id} epoch {args.epoch} listening on {args.host}:{args.port}")
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()
        renewer.stop()


if __name__ == "__main__":
    main()
