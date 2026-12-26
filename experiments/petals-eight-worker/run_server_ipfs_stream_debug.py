#!/usr/bin/env python3
"""Run the single-worker Petals server with Hivemind P2P stream tracing."""
from __future__ import annotations

from hivemind.p2p import P2P
from hivemind.p2p.p2p_daemon_bindings.control import ControlClient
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

# Trace the worker's local incoming-stream callback, below Hivemind RPC dispatch.
_original_control_handler = ControlClient._handler

async def _matrixflow_trace_control_handler(self, reader, writer):
    print(
        f"MFC_SERVER_CONTROL_STREAM=ENTER listen={self.listen_maddr} "
        f"registered_handlers={sorted(self.handlers)}",
        flush=True,
    )
    try:
        await _original_control_handler(self, reader, writer)
    except Exception as exc:
        print(
            f"MFC_SERVER_CONTROL_STREAM=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    finally:
        print("MFC_SERVER_CONTROL_STREAM=EXIT", flush=True)

ControlClient._handler = _matrixflow_trace_control_handler

_original_add_binary_stream_handler = P2P.add_binary_stream_handler

async def _matrixflow_trace_add_binary_stream_handler(self, name, handler, balanced=False):
    result = await _original_add_binary_stream_handler(self, name, handler, balanced=balanced)
    if str(name).endswith(".rpc_inference"):
        control = self._client.control
        print(
            f"MFC_SERVER_P2P_LISTENER_READY listen={control.listen_maddr} "
            f"handlers={sorted(control.handlers)} "
            f"listen_task_done={self._listen_task.done() if self._listen_task else None}",
            flush=True,
        )

        async def _echo_handler(stream_info, reader, writer):
            print(
                f"MFC_SERVER_RAW_ECHO=ENTER peer={stream_info.peer_id} proto={stream_info.proto}",
                flush=True,
            )
            try:
                payload = await reader.readexactly(8)
                print(f"MFC_SERVER_RAW_ECHO=RECEIVED bytes={len(payload)}", flush=True)
                writer.write(b"MFC_ECHO:" + payload)
                await writer.drain()
                print("MFC_SERVER_RAW_ECHO=RESPONSE_SENT", flush=True)
            except Exception as exc:
                print(
                    f"MFC_SERVER_RAW_ECHO=ERROR type={type(exc).__name__} message={exc}",
                    flush=True,
                )
                raise
            finally:
                writer.close()
                print("MFC_SERVER_RAW_ECHO=EXIT", flush=True)

        await _original_add_binary_stream_handler(
            self, "MatrixFlowStreamProbe.echo", _echo_handler, balanced=False
        )
        print("MFC_SERVER_RAW_ECHO=REGISTERED", flush=True)
    return result

P2P.add_binary_stream_handler = _matrixflow_trace_add_binary_stream_handler


print("MFC_SERVER_P2P_STREAM_TRACE=INSTALLED", flush=True)

if __name__ == "__main__":
    petals_server_runtime.main()
