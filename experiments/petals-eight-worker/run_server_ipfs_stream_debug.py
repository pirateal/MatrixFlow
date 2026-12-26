#!/usr/bin/env python3
"""Run the single-worker Petals server with Hivemind P2P stream tracing."""
from __future__ import annotations

from hivemind.p2p import P2P
from petals.server.handler import TransformerConnectionHandler

# Import the base entry point to install MatrixFlow's DHT adapter and the
# annotation-preserving rpc_inference method wrapper; this does not start it.
import run_server_ipfs as petals_server_runtime

TransformerConnectionHandler._collect_rpc_handlers()
_handler_names = [
    item.method_name for item in TransformerConnectionHandler._rpc_handlers or []
]
print("MFC_SERVER_RPC_METHODS=" + ",".join(_handler_names), flush=True)
if "rpc_inference" not in _handler_names:
    raise RuntimeError(
        "Hivemind did not register TransformerConnectionHandler.rpc_inference"
    )

# Trace the actual incoming protobuf stream handler. This marker fires before
# Petals waits for the first ExpertRequest, so it distinguishes stream delivery
# from Petals' own method dispatch.
_original_add_protobuf_stream_handler = P2P._add_protobuf_stream_handler


async def _matrixflow_trace_add_protobuf_stream_handler(
    self, name, handler, input_protobuf_type, *args, **kwargs
):
    if not str(name).endswith(".rpc_inference"):
        return await _original_add_protobuf_stream_handler(
            self, name, handler, input_protobuf_type, *args, **kwargs
        )

    print(
        f"MFC_SERVER_P2P_STREAM_REGISTER=START name={name} "
        f"input_type={getattr(input_protobuf_type, '__name__', input_protobuf_type)}",
        flush=True,
    )
    original_handler = handler

    async def _matrixflow_traced_stream_handler(requests, context):
        print(
            f"MFC_SERVER_P2P_STREAM_HANDLER=ENTER name={name} "
            f"remote_peer={context.remote_id}",
            flush=True,
        )
        try:
            async for response in original_handler(requests, context):
                print(
                    f"MFC_SERVER_P2P_STREAM_HANDLER=RESPONSE "
                    f"tensors={len(response.tensors)}",
                    flush=True,
                )
                yield response
        except Exception as exc:
            print(
                f"MFC_SERVER_P2P_STREAM_HANDLER=ERROR "
                f"type={type(exc).__name__} message={exc}",
                flush=True,
            )
            raise
        finally:
            print("MFC_SERVER_P2P_STREAM_HANDLER=EXIT", flush=True)

    try:
        result = await _original_add_protobuf_stream_handler(
            self,
            name,
            _matrixflow_traced_stream_handler,
            input_protobuf_type,
            *args,
            **kwargs,
        )
    except Exception as exc:
        print(
            f"MFC_SERVER_P2P_STREAM_REGISTER=ERROR "
            f"type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    print(f"MFC_SERVER_P2P_STREAM_REGISTER=PASS name={name}", flush=True)
    return result


P2P._add_protobuf_stream_handler = _matrixflow_trace_add_protobuf_stream_handler

print("MFC_SERVER_P2P_STREAM_TRACE=INSTALLED", flush=True)

if __name__ == "__main__":
    petals_server_runtime.main()
