#!/usr/bin/env python3
"""Run the normal MatrixFlow Petals server with an S2S metadata-preservation bridge.

Petals' client emits next_servers in each decode request. This wrapper preserves
those per-step fields through the server's iterate_rpc_inference generator so
TransformerConnectionHandler._push_outputs can forward activations directly to
the next Petals peer instead of returning them to the client for another RPC.
"""
from __future__ import annotations

import json
import run_server_ipfs as base
import petals.server.handler as handler_module

_original_iterate = handler_module.iterate_rpc_inference


async def _matrixflow_iterate_rpc_inference(*args, **kwargs):
    source = kwargs.get("input_iterator")
    if source is None:
        raise RuntimeError("Petals iterate_rpc_inference missing input_iterator")
    current_metadata: dict = {}

    async def _capture_input():
        async for request, metadata in source:
            current_metadata.clear()
            current_metadata.update(metadata or {})
            yield request, metadata

    kwargs["input_iterator"] = _capture_input()
    async for item in _original_iterate(*args, **kwargs):
        if not isinstance(item, tuple) or len(item) != 3:
            raise RuntimeError(
                "Pinned Petals runtime did not return (outputs, can_push, step_metadata); "
                f"received tuple_len={len(item) if isinstance(item, tuple) else 'non-tuple'}"
            )
        output_tensors, can_push, step_metadata = item
        merged = dict(step_metadata or {})
        for key in ("next_servers", "session_id", "step_id", "pushed"):
            if key in current_metadata:
                merged[key] = current_metadata[key]
        next_servers = merged.get("next_servers") or []
        if next_servers:
            print(
                "MFC_SERVER_S2S_METADATA=PASS "
                + json.dumps(
                    {
                        "step_id": merged.get("step_id"),
                        "next_server_count": len(next_servers),
                        "next_peer_id": next_servers[0][0],
                        "next_blocks": [next_servers[0][2], next_servers[0][3]],
                        "can_push": bool(can_push),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        yield output_tensors, can_push, merged


handler_module.iterate_rpc_inference = _matrixflow_iterate_rpc_inference
print("MFC_SERVER_S2S_METADATA_BRIDGE=INSTALLED", flush=True)
base.main()
