#!/usr/bin/env python3
"""Run Petals with MatrixFlow DHT bootstrap and inference-handler tracing."""
from __future__ import annotations

from typing import AsyncIterator

from hivemind.p2p import P2PContext
from hivemind.proto import runtime_pb2
from petals.server import server as petals_server_module
from petals.server.handler import TransformerConnectionHandler

from ipfs_hivemind_patch import MatrixFlowIPFSDHT

# Preserve the exact annotations required by Hivemind's RPC handler registry.
# The wrapper only observes stream dispatch and delegates unchanged.
_original_rpc_inference = TransformerConnectionHandler.rpc_inference


async def _matrixflow_traced_rpc_inference(
    self,
    requests: AsyncIterator[runtime_pb2.ExpertRequest],
    context: P2PContext,
) -> AsyncIterator[runtime_pb2.ExpertResponse]:
    print("MFC_SERVER_RPC_INFERENCE=ENTER", flush=True)
    try:
        async for response in _original_rpc_inference(self, requests, context):
            print("MFC_SERVER_RPC_INFERENCE=RESPONSE", flush=True)
            yield response
    except BaseException as exc:
        # asyncio.CancelledError inherits BaseException, not Exception, on the
        # Python versions used by the GitHub runner. Logging this distinction
        # tells us whether the stream is cancelled by the transport/client
        # before Petals can emit its first inference response.
        print(
            f"MFC_SERVER_RPC_INFERENCE=TERMINATED type={type(exc).__name__} "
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
