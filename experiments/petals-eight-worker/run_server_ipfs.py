#!/usr/bin/env python3
"""Run Petals with MatrixFlow DHT bootstrap and inference-handler tracing."""
from __future__ import annotations

from petals.server import server as petals_server_module
from petals.server.handler import TransformerConnectionHandler

from ipfs_hivemind_patch import MatrixFlowIPFSDHT

# Trace server-side entry into the bidirectional inference RPC. This wrapper
# does not consume or alter requests; it records whether Hivemind dispatches
# the stream to Petals before delegating to the original implementation.
_original_rpc_inference = TransformerConnectionHandler.rpc_inference


async def _matrixflow_traced_rpc_inference(self, requests, context):
    print("MFC_SERVER_RPC_INFERENCE=ENTER", flush=True)
    try:
        async for response in _original_rpc_inference(self, requests, context):
            print("MFC_SERVER_RPC_INFERENCE=RESPONSE", flush=True)
            yield response
    except Exception as exc:
        print(
            f"MFC_SERVER_RPC_INFERENCE=ERROR type={type(exc).__name__} "
            f"message={exc}",
            flush=True,
        )
        raise
    finally:
        print("MFC_SERVER_RPC_INFERENCE=EXIT", flush=True)


TransformerConnectionHandler.rpc_inference = _matrixflow_traced_rpc_inference

# Keep the original Petals Server implementation and model RPCs. Only replace
# the DHT constructor so its libp2p transport joins public IPFS before using
# the provided Petals initial_peers for Hivemind model-block discovery.
petals_server_module.DHT = MatrixFlowIPFSDHT

from petals.cli.run_server import main


if __name__ == "__main__":
    print("MFC_SERVER_RPC_INFERENCE_TRACE=INSTALLED", flush=True)
    main()
