#!/usr/bin/env python3
"""Attach Hivemind's Petals DHT to an IPFS-bootstrapped libp2p transport.

P2P.create(use_ipfs=True) bootstraps the transport into the public IPFS/libp2p
swarm. Hivemind DHT still receives Petals initial_peers separately and uses
them for its own model-block key/value DHT. DHTNode.create supports a supplied
P2P object together with initial_peers; this adapter connects those two roles.
"""
from __future__ import annotations

import asyncio
import threading
from typing import Any

from hivemind import DHT as _HivemindDHT
from hivemind import P2P


def _run_sync(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: list[Any] = []
    errors: list[BaseException] = []

    def runner():
        try:
            result.append(asyncio.run(coro))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=runner, name="matrixflow-p2p-bootstrap")
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    return result[0]


class MatrixFlowIPFSDHT(_HivemindDHT):
    """Hivemind DHT using public IPFS bootstrap for libp2p peer routing."""

    def __init__(self, *args, **kwargs):
        supplied_p2p = kwargs.pop("p2p", None)
        self._matrixflow_p2p = supplied_p2p

        if supplied_p2p is None:
            host_maddrs = kwargs.pop("host_maddrs", ["/ip4/0.0.0.0/tcp/0"])
            announce_maddrs = kwargs.pop("announce_maddrs", None)
            use_relay = kwargs.pop("use_relay", True)
            use_auto_relay = kwargs.pop("use_auto_relay", True)
            startup_timeout = kwargs.pop("startup_timeout", 180)
            force_reachability = kwargs.pop("force_reachability", "private")
            dht_mode = kwargs.pop("dht_mode", "client")
            auto_nat = kwargs.pop("auto_nat", True)
            nat_port_map = kwargs.pop("nat_port_map", True)
            idle_timeout = kwargs.pop("idle_timeout", 180)
            conn_manager = kwargs.pop("conn_manager", True)
            tls = kwargs.pop("tls", True)
            trusted_relays = kwargs.pop("trusted_relays", None)

            # Do not pass initial_peers to P2P.create: use_ipfs=True and
            # user-defined initial_peers are mutually exclusive in Hivemind.
            # The Petals peers remain in kwargs for Hivemind DHTNode bootstrap.
            self._matrixflow_p2p = _run_sync(
                P2P.create(
                    use_ipfs=True,
                    host_maddrs=host_maddrs,
                    announce_maddrs=announce_maddrs,
                    use_relay=use_relay,
                    use_auto_relay=use_auto_relay,
                    startup_timeout=startup_timeout,
                    force_reachability=force_reachability,
                    dht_mode=dht_mode,
                    auto_nat=auto_nat,
                    nat_port_map=nat_port_map,
                    idle_timeout=idle_timeout,
                    conn_manager=conn_manager,
                    tls=tls,
                    trusted_relays=trusted_relays,
                )
            )

        try:
            super().__init__(*args, p2p=self._matrixflow_p2p, **kwargs)
        except Exception:
            if self._matrixflow_p2p is not None:
                _run_sync(self._matrixflow_p2p.shutdown())
                self._matrixflow_p2p = None
            raise

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            p2p, self._matrixflow_p2p = self._matrixflow_p2p, None
            if p2p is not None:
                _run_sync(p2p.shutdown())
