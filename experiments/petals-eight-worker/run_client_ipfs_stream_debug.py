#!/usr/bin/env python3
"""Run the single-worker Petals test with Hivemind P2P stream boundary tracing."""
from __future__ import annotations

import os

os.environ['MFC_RUN_RAW_STREAM_PROBE'] = '1'

from hivemind.p2p import P2P
from multiaddr import Multiaddr, protocols
from hivemind.proto import runtime_pb2

# Trace the real libp2p stream open. This separates stream negotiation from
# sending the first ExpertRequest into the stream.
_original_call_binary_stream_handler = P2P.call_binary_stream_handler


async def _matrixflow_trace_call_binary_stream_handler(self, peer_id, handler_name):
    is_inference = str(handler_name).endswith(".rpc_inference")
    is_echo = str(handler_name) == "MatrixFlowStreamProbe.echo"
    if not (is_inference or is_echo):
        return await _original_call_binary_stream_handler(self, peer_id, handler_name)

    marker = "MFC_CLIENT_P2P_STREAM_OPEN" if is_inference else "MFC_CLIENT_RAW_ECHO_OPEN"
    print(f"{marker}=START handler={handler_name} peer={peer_id}", flush=True)
    try:
        result = await _original_call_binary_stream_handler(self, peer_id, handler_name)
    except Exception as exc:
        print(
            f"{marker}=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    print(
        f"{marker}=PASS handler={handler_name} stream={result[0]!r}",
        flush=True,
    )
    return result


P2P.call_binary_stream_handler = _matrixflow_trace_call_binary_stream_handler

# Log the point where the ExpertRequest is actually written to the P2P stream.
# The base Petals queue trace happens before Hivemind calls send_protobuf.
_original_send_protobuf = P2P.send_protobuf


async def _matrixflow_trace_send_protobuf(protobuf, writer):
    if not isinstance(protobuf, runtime_pb2.ExpertRequest):
        return await _original_send_protobuf(protobuf, writer)

    print(
        f"MFC_CLIENT_P2P_STREAM_SEND=START uid={protobuf.uid!r} "
        f"tensors={len(protobuf.tensors)} metadata_bytes={len(protobuf.metadata)}",
        flush=True,
    )
    try:
        result = await _original_send_protobuf(protobuf, writer)
    except Exception as exc:
        print(
            f"MFC_CLIENT_P2P_STREAM_SEND=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    print("MFC_CLIENT_P2P_STREAM_SEND=PASS", flush=True)
    return result


P2P.send_protobuf = staticmethod(_matrixflow_trace_send_protobuf)

# Observe the first server response or an explicit remote RPC error.
_original_receive_protobuf = P2P.receive_protobuf


async def _matrixflow_trace_receive_protobuf(input_protobuf_type, reader):
    if input_protobuf_type is not runtime_pb2.ExpertResponse:
        return await _original_receive_protobuf(input_protobuf_type, reader)

    print("MFC_CLIENT_P2P_STREAM_RECEIVE=WAIT", flush=True)
    try:
        response, error = await _original_receive_protobuf(input_protobuf_type, reader)
    except Exception as exc:
        print(
            f"MFC_CLIENT_P2P_STREAM_RECEIVE=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    if error is not None:
        print(
            f"MFC_CLIENT_P2P_STREAM_RECEIVE=RPC_ERROR message={error.message}",
            flush=True,
        )
    else:
        print(
            f"MFC_CLIENT_P2P_STREAM_RECEIVE=PASS tensors={len(response.tensors)}",
            flush=True,
        )
    return response, error


P2P.receive_protobuf = staticmethod(_matrixflow_trace_receive_protobuf)

# The UNIX multiaddr value must encode an absolute socket path. With the
# previous "/unix/tmp/..." spelling, go-libp2p-daemon decoded the address as
# the relative filesystem path "tmp/...", while Python listened on "/tmp/...".
# The extra slash makes the serialized UNIX path absolute on both endpoints.
P2P._UNIX_SOCKET_PREFIX = "/unix/%2Ftmp/hivemind-"
_probe_unix_maddr = Multiaddr(P2P._UNIX_SOCKET_PREFIX + "matrixflow-probe.sock")
_probe_unix_path = _probe_unix_maddr.value_for_protocol(protocols.P_UNIX)
if b"/tmp/hivemind-matrixflow-probe.sock" not in _probe_unix_maddr.to_bytes():
    raise RuntimeError(
        "Hivemind UNIX multiaddr did not serialize an absolute /tmp path: "
        + repr(_probe_unix_maddr.to_bytes())
    )
if _probe_unix_path != "/tmp/hivemind-matrixflow-probe.sock":
    raise RuntimeError("Unexpected Python UNIX socket path: " + repr(_probe_unix_path))
print("MFC_P2PD_UNIX_MADDR_ABSOLUTE_PATH=PASS path=" + _probe_unix_path, flush=True)

print("MFC_P2PD_UNIX_SOCKET_PREFIX=" + P2P._UNIX_SOCKET_PREFIX, flush=True)

print("MFC_CLIENT_P2P_STREAM_TRACE=INSTALLED", flush=True)

# Import after installing the probes. The base client keeps its route checks,
# direct-forward baseline and one-token InferenceSession diagnostic unchanged.
import run_client_ipfs as petals_client


if __name__ == "__main__":
    raise SystemExit(petals_client.main())
