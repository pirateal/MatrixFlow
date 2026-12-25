#!/usr/bin/env python3
"""Bridge Petals' Hivemind DHT bootstrap to IPFS-bootstrapped libp2p.

Hivemind's DHTNode.create already has a use_ipfs mode. In this mode it creates
the P2P transport from public IPFS bootstrap peers but intentionally omits
Petals initial_peers from P2P.create. The Hivemind DHT then separately pings
its initial_peers by PeerID. We add their multiaddresses to the P2P address
book first, so those DHT pings can route to the correct Petals bootstrap nodes.

The patch runs inside Hivemind's DHT process and event loop; no P2P child
process/socket is passed across a multiprocessing boundary.
"""
from __future__ import annotations

from hivemind import DHT as _HivemindDHT, P2P
from hivemind.dht.node import DHTNode
from hivemind.p2p.p2p_daemon_bindings.datastructures import PeerID
from multiaddr import Multiaddr


_ORIGINAL_DHTNODE_CREATE = DHTNode.create.__func__


async def _matrixflow_dhtnode_create(
    cls,
    p2p=None,
    initial_peers=None,
    **kwargs,
):
    use_ipfs = bool(kwargs.get("use_ipfs", False))
    if p2p is not None or not use_ipfs or not initial_peers:
        return await _ORIGINAL_DHTNODE_CREATE(
            cls, p2p=p2p, initial_peers=initial_peers, **kwargs
        )

    # P2P-only options are consumed here; DHTNode.create requires kwargs to be
    # empty when a pre-created P2P instance is passed.
    p2p_options = {
        "use_ipfs": kwargs.pop("use_ipfs"),
        "use_relay": kwargs.pop("use_relay", True),
        "use_auto_relay": kwargs.pop("use_auto_relay", True),
        "host_maddrs": kwargs.pop("host_maddrs", ["/ip4/0.0.0.0/tcp/0"]),
        "announce_maddrs": kwargs.pop("announce_maddrs", None),
        "startup_timeout": kwargs.pop("startup_timeout", 180),
        "force_reachability": kwargs.pop("force_reachability", "private"),
        "dht_mode": kwargs.pop(
            "dht_mode", "client" if kwargs.get("client_mode", False) else "server"
        ),
        "auto_nat": kwargs.pop("auto_nat", True),
        "nat_port_map": kwargs.pop("nat_port_map", True),
        "idle_timeout": kwargs.pop("idle_timeout", 180),
        "conn_manager": kwargs.pop("conn_manager", True),
        "tls": kwargs.pop("tls", True),
        "trusted_relays": kwargs.pop("trusted_relays", None),
    }

    p2p = await P2P.create(**p2p_options)

    try:
        # IPFS bootstrap supplies public relay discovery. Seed the transport's
        # peer address book with the explicit Petals bootstrap multiaddresses
        # before Hivemind calls its DHT PING RPCs by PeerID.
        for address in initial_peers:
            multiaddr = Multiaddr(address)
            peer_id = PeerID.from_base58(multiaddr["p2p"])
            await p2p._client.connect(peer_id, [multiaddr])

        node = await _ORIGINAL_DHTNODE_CREATE(
            cls,
            p2p=p2p,
            initial_peers=initial_peers,
            **kwargs,
        )
        # The original code sees a supplied P2P instance and assumes the caller
        # owns its shutdown. Here we created it inside DHTNode's own process,
        # so let the node close it on shutdown.
        node._should_shutdown_p2p = True
        return node
    except Exception:
        await p2p.shutdown()
        raise


# Patch the class object used by hivemind.dht.dht's child process.
DHTNode.create = classmethod(_matrixflow_dhtnode_create)


class MatrixFlowIPFSDHT(_HivemindDHT):
    """Original Hivemind DHT with IPFS bootstrap and explicit Petals peer dials."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("use_ipfs", True)
        kwargs.setdefault("use_relay", True)
        kwargs.setdefault("use_auto_relay", True)
        kwargs.setdefault("host_maddrs", ["/ip4/0.0.0.0/tcp/0"])
        kwargs.setdefault("force_reachability", "private")
        kwargs.setdefault("dht_mode", "client")
        kwargs.setdefault("startup_timeout", 180)
        kwargs.setdefault("idle_timeout", 180)
        super().__init__(*args, **kwargs)
