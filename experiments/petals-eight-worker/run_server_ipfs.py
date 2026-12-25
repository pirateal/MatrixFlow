#!/usr/bin/env python3
"""Run the original Petals server with MatrixFlow's IPFS-bootstrap DHT adapter."""
from __future__ import annotations

from petals.server import server as petals_server_module

from ipfs_hivemind_patch import MatrixFlowIPFSDHT

# Keep the original Petals Server implementation and model RPCs. Only replace
# the DHT constructor so its libp2p transport joins public IPFS before using
# the provided Petals initial_peers for Hivemind model-block discovery.
petals_server_module.DHT = MatrixFlowIPFSDHT

from petals.cli.run_server import main


if __name__ == "__main__":
    main()
