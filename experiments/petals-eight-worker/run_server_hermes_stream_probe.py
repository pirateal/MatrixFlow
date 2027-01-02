#!/usr/bin/env python3
"""Run the single-worker Petals server with Hivemind P2P stream tracing."""
from __future__ import annotations

import asyncio
import hashlib
import os
import json

import torch

# Enforce the four-thread allocation inside the actual long-running worker process.
MFC_TORCH_THREADS = int(os.environ.get("MFC_TORCH_THREADS", "4"))
torch.set_num_threads(MFC_TORCH_THREADS)
torch.set_num_interop_threads(1)
if torch.get_num_threads() != 4:
    raise RuntimeError(f"Expected exactly four PyTorch intra-op threads, got {torch.get_num_threads()}")
print(f"WORKER_RUNTIME_CPU_THREADS=PASS intra={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)

os.environ["GOLOG_LOG_LEVEL"] = "debug"

from multiaddr import Multiaddr, protocols
from hivemind.p2p.p2p_daemon_bindings.datastructures import StreamInfo
from hivemind.p2p.p2p_daemon_bindings.utils import write_pbmsg
from hivemind.p2p import P2P
from hivemind.p2p.p2p_daemon_bindings.control import ControlClient
from petals.server.handler import TransformerConnectionHandler

# Import the base entry point to install MatrixFlow's DHT adapter and the
# annotation-preserving rpc_inference method wrapper; this does not start it.
import run_server_ipfs as petals_server_runtime

# The UNIX multiaddr value must encode an absolute socket path. With the
# previous "/unix/tmp/..." spelling, go-libp2p-daemon decoded the address as
# the relative filesystem path "tmp/...", while Python listened on "/tmp/...".
# The extra slash makes the serialized UNIX path absolute on both endpoints.
# run_server_ipfs imported MatrixFlowIPFSDHT before this point. That adapter
# selects the correct absolute Unix socket form for the pinned multiaddr
# codec (percent-encoded /tmp or the compatible //tmp spelling). Preserve
# that selection rather than forcing one spelling here.
_probe_unix_maddr = Multiaddr(P2P._UNIX_SOCKET_PREFIX + "matrixflow-probe.sock")
_probe_unix_path = _probe_unix_maddr.value_for_protocol(protocols.P_UNIX)
if (
    not _probe_unix_path.startswith("/")
    or _probe_unix_path.lstrip("/") != "tmp/hivemind-matrixflow-probe.sock"
):
    raise RuntimeError(
        "Hivemind UNIX multiaddr is not an absolute /tmp path: "
        + repr(_probe_unix_path)
    )
print("MFC_P2PD_UNIX_MADDR_ABSOLUTE_PATH=PASS path=" + _probe_unix_path, flush=True)

print("MFC_P2PD_UNIX_SOCKET_PREFIX=" + P2P._UNIX_SOCKET_PREFIX, flush=True)

SERVER_STREAM_CHUNK_BYTES = int(os.environ.get("MFC_P2P_SEND_CHUNK_BYTES", "16384"))


async def _matrixflow_chunked_send_raw_data(data, writer, *, chunk_size=SERVER_STREAM_CHUNK_BYTES):
    writer.write(len(data).to_bytes(P2P.HEADER_LEN, P2P.BYTEORDER))
    await asyncio.wait_for(writer.drain(), timeout=60)
    view = memoryview(data)
    for offset in range(0, len(view), chunk_size):
        writer.write(view[offset:offset + chunk_size])
        await asyncio.wait_for(writer.drain(), timeout=60)


P2P.send_raw_data = staticmethod(_matrixflow_chunked_send_raw_data)
print(
    f"MFC_P2P_CHUNKED_SEND=ENABLED chunk_bytes={SERVER_STREAM_CHUNK_BYTES} "
    "drain_after_each_chunk=True",
    flush=True,
)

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
                size = int.from_bytes(await reader.readexactly(8), "big")
                if size > 8 * 1024 * 1024:
                    raise ValueError(f"raw echo payload exceeds 8 MiB: {size}")
                payload = await reader.readexactly(size)
                digest = hashlib.sha256(payload).hexdigest()
                print(
                    f"MFC_SERVER_RAW_ECHO=RECEIVED bytes={size} sha256={digest}",
                    flush=True,
                )
                writer.write(size.to_bytes(8, "big"))
                await asyncio.wait_for(writer.drain(), timeout=60)
                for offset in range(0, len(payload), SERVER_STREAM_CHUNK_BYTES):
                    writer.write(payload[offset:offset + SERVER_STREAM_CHUNK_BYTES])
                    await asyncio.wait_for(writer.drain(), timeout=60)
                print(
                    f"MFC_SERVER_RAW_ECHO=RESPONSE_SENT bytes={size} sha256={digest}",
                    flush=True,
                )
            except BaseException as exc:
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

        # Test the Python callback listener locally, bypassing libp2p entirely.
        # If this passes while remote echo fails, the defect is below this Unix
        # socket boundary in the p2pd/libp2p incoming-stream path.
        async def _run_local_listener_probe():
            listen_maddr = control.listen_maddr
            socket_path = listen_maddr.value_for_protocol(protocols.P_UNIX)
            if not os.path.exists(socket_path):
                raise RuntimeError(
                    f"ControlClient Unix listener socket does not exist: {socket_path}"
                )
            reader, writer = await asyncio.open_unix_connection(socket_path)
            local_stream = StreamInfo(
                peer_id=self.peer_id,
                addr=Multiaddr("/ip4/127.0.0.1/tcp/9"),
                proto="MatrixFlowStreamProbe.echo",
            )
            await write_pbmsg(writer, local_stream.to_protobuf())
            payload = b"MFCSLF01"
            writer.write(len(payload).to_bytes(8, "big") + payload)
            await writer.drain()
            response_length = int.from_bytes(
                await asyncio.wait_for(reader.readexactly(8), timeout=10),
                "big",
            )
            response = await asyncio.wait_for(
                reader.readexactly(response_length),
                timeout=10,
            )
            if response_length != len(payload) or response != payload:
                raise RuntimeError(
                    f"Local stream listener returned unexpected data: {response!r}"
                )
            writer.close()
            await writer.wait_closed()
            print("MFC_SERVER_LOCAL_LISTENER_SELFTEST=PASS", flush=True)

        await _run_local_listener_probe()
    return result

P2P.add_binary_stream_handler = _matrixflow_trace_add_binary_stream_handler


print("MFC_SERVER_P2P_STREAM_TRACE=INSTALLED", flush=True)

# Surface the Go p2pd stream-handler diagnostics that Hivemind normally logs
# only at DEBUG. In particular, go-libp2p-daemon/stream.go reports
# "error dialing handler" when it cannot connect to the registered Unix socket.
_original_p2pd_log = P2P._log_p2pd_message

def _matrixflow_trace_p2pd_log(line):
    try:
        record = json.loads(line)
        message = str(record.get("msg", ""))
        error = str(record.get("error", ""))
        combined = (message + " " + error).lower()
        if any(term in combined for term in (
            "stream", "handler", "dialing", "protocol", "reset"
        )):
            print(
                "MFC_P2PD_STREAM_LOG "
                f"caller={record.get('caller')} level={record.get('level')} "
                f"message={message} error={error}",
                flush=True,
            )
    except Exception:
        pass
    return _original_p2pd_log(line)

P2P._log_p2pd_message = staticmethod(_matrixflow_trace_p2pd_log)


if __name__ == "__main__":
    petals_server_runtime.main()
