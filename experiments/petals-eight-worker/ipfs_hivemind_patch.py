#!/usr/bin/env python3
"""Make original Petals/Hivemind use IPFS bootstrap for libp2p transport.

Hivemind DHTNode.create explicitly supports this arrangement:
- DHT receives Petals initial_peers for its own key/value routing table.
- use_ipfs=True tells the transport P2P.create() to bootstrap from public IPFS.
- DHTNode.create deliberately does not pass Petals initial_peers into P2P.create
  when use_ipfs=True, but still uses them afterwards to bootstrap the Hivemind
  DHT routing table.

This keeps transport bootstrap and Petals model-block discovery separate.
"""
from __future__ import annotations

from hivemind import DHT as _HivemindDHT


class MatrixFlowIPFSDHT(_HivemindDHT):
    """Original Hivemind DHT with public IPFS/libp2p transport bootstrap."""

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
