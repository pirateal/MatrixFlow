#!/usr/bin/env python3
"""Run Petals with MatrixFlow DHT bootstrap and inference-handler tracing."""
from __future__ import annotations

from typing import AsyncIterator

from hivemind.p2p import P2P, P2PContext
from hivemind.proto import runtime_pb2
from hivemind.proto.p2pd_pb2 import RPCError
import time
import os
import json
import torch
from collections import defaultdict

# The runner exposes four online CPUs. Make PyTorch use the worker's full
# configured CPU allotment instead of inheriting the previous one-thread cap.
SERVER_TORCH_THREADS = max(
    1, int(os.environ.get("MFC_TORCH_THREADS", os.environ.get("OMP_NUM_THREADS", "4")))
)
torch.set_num_threads(SERVER_TORCH_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    # PyTorch may already have initialized its inter-op pool during imports.
    pass

try:
    _cpu_affinity = sorted(os.sched_getaffinity(0))
except (AttributeError, OSError):
    _cpu_affinity = "unknown"

print(
    f"MFC_SERVER_CPU_CONFIG=torch_threads={torch.get_num_threads()} "
    f"interop_threads=1 cpu_count={os.cpu_count()} affinity={_cpu_affinity}",
    flush=True,
)

from petals.server import server as petals_server_module
from petals.server.handler import TransformerConnectionHandler
from petals.server.backend import TransformerBackend

from ipfs_hivemind_patch import MatrixFlowIPFSDHT

# Profile the actual transformer block kernels, separately from time spent
# waiting for RPC requests or sending tensors over libp2p.
_backend_profile_stats = defaultdict(lambda: {"calls": 0, "seconds": 0.0})
_original_backend_inference_step = TransformerBackend.inference_step


def _matrixflow_profile_backend_inference_step(self, hidden_states, hypo_ids, inference_info):
    started = time.perf_counter()
    try:
        return _original_backend_inference_step(self, hidden_states, hypo_ids, inference_info)
    finally:
        elapsed = time.perf_counter() - started
        block_uid = str(getattr(inference_info, "uid", getattr(self, "name", "unknown")))
        stats = _backend_profile_stats[block_uid]
        stats["calls"] += 1
        stats["seconds"] += elapsed
        print(
            "MFC_SERVER_BLOCK_COMPUTE=PASS "
            + json.dumps(
                {
                    "block": block_uid,
                    "seconds": round(elapsed, 6),
                    "calls_for_block": stats["calls"],
                    "shape": list(hidden_states.shape),
                    "dtype": str(hidden_states.dtype),
                },
                sort_keys=True,
            ),
            flush=True,
        )


TransformerBackend.inference_step = _matrixflow_profile_backend_inference_step

# Count server-to-server tensor pushes. A zero count means the model is
# forwarding activations through the client rather than using rpc_push hops.
_original_rpc_push = TransformerConnectionHandler.rpc_push


async def _matrixflow_profile_rpc_push(
    self,
    request: runtime_pb2.ExpertRequest,
    context: P2PContext,
) -> runtime_pb2.ExpertResponse:
    started = time.perf_counter()
    try:
        result = await _original_rpc_push(self, request, context)
    except BaseException as exc:
        print(
            f"MFC_SERVER_RPC_PUSH=ERROR type={type(exc).__name__} message={exc}",
            flush=True,
        )
        raise
    print(
        "MFC_SERVER_RPC_PUSH=PASS "
        + json.dumps(
            {
                "uid": request.uid,
                "tensors": len(request.tensors),
                "protobuf_bytes": len(request.SerializeToString()),
                "seconds": round(time.perf_counter() - started, 6),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return result


TransformerConnectionHandler.rpc_push = _matrixflow_profile_rpc_push

# Observe the server-side decision to forward an activation to the next peer.
_original_push_outputs = TransformerConnectionHandler._push_outputs


async def _matrixflow_profile_push_outputs(self, request, serialized_outputs, metadata):
    next_servers = metadata.get("next_servers") if isinstance(metadata, dict) else None
    print(
        "MFC_SERVER_PUSH_OUTPUTS="
        + json.dumps(
            {
                "uid": request.uid,
                "step_id": metadata.get("step_id") if isinstance(metadata, dict) else None,
                "next_server_count": len(next_servers or []),
                "pushed": bool(metadata.get("pushed")) if isinstance(metadata, dict) else False,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return await _original_push_outputs(self, request, serialized_outputs, metadata)


TransformerConnectionHandler._push_outputs = _matrixflow_profile_push_outputs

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

# Instrument the actual server-side protobuf stream. A handler ENTER marker is
# not proof that the request arrived: this records the first ExpertRequest,
# its full protobuf byte size, RPC error/end markers, and response writes.
_original_server_receive_protobuf = P2P.receive_protobuf

async def _matrixflow_server_receive_protobuf(input_protobuf_type, reader):
    is_request = input_protobuf_type is runtime_pb2.ExpertRequest
    if is_request:
        print("MFC_SERVER_P2P_RECEIVE=WAIT", flush=True)
    started = time.perf_counter()
    try:
        message, error = await _original_server_receive_protobuf(input_protobuf_type, reader)
    except BaseException as exc:
        if is_request:
            print(
                f"MFC_SERVER_P2P_RECEIVE=ERROR type={type(exc).__name__} "
                f"message={exc} elapsed={time.perf_counter() - started:.6f}",
                flush=True,
            )
        raise
    if is_request:
        if error is not None:
            label = "END_OF_STREAM" if not error.message else "RPC_ERROR"
            print(
                f"MFC_SERVER_P2P_RECEIVE={label} message={error.message!r} "
                f"elapsed={time.perf_counter() - started:.6f}",
                flush=True,
            )
        elif message is not None:
            print(
                f"MFC_SERVER_P2P_RECEIVE=PASS uid={message.uid!r} "
                f"tensors={len(message.tensors)} metadata_bytes={len(message.metadata)} "
                f"protobuf_bytes={len(message.SerializeToString())} "
                f"elapsed={time.perf_counter() - started:.6f}",
                flush=True,
            )
    return message, error

P2P.receive_protobuf = staticmethod(_matrixflow_server_receive_protobuf)

_original_server_send_protobuf = P2P.send_protobuf

async def _matrixflow_server_send_protobuf(protobuf, writer):
    is_response = isinstance(protobuf, runtime_pb2.ExpertResponse)
    is_rpc_error = isinstance(protobuf, RPCError)
    if not is_response and not is_rpc_error:
        return await _original_server_send_protobuf(protobuf, writer)
    if is_response:
        label = "RESPONSE"
        detail = f"tensors={len(protobuf.tensors)} protobuf_bytes={len(protobuf.SerializeToString())}"
    else:
        label = "END_OF_STREAM" if not protobuf.message else "RPC_ERROR"
        detail = f"message={protobuf.message!r}"
    started = time.perf_counter()
    print(f"MFC_SERVER_P2P_SEND={label}:START {detail}", flush=True)
    try:
        result = await _original_server_send_protobuf(protobuf, writer)
    except BaseException as exc:
        print(
            f"MFC_SERVER_P2P_SEND={label}:ERROR type={type(exc).__name__} "
            f"message={exc} elapsed={time.perf_counter() - started:.6f}",
            flush=True,
        )
        raise
    print(
        f"MFC_SERVER_P2P_SEND={label}:PASS elapsed={time.perf_counter() - started:.6f}",
        flush=True,
    )
    return result

P2P.send_protobuf = staticmethod(_matrixflow_server_send_protobuf)

# Wrap the async request iterator too, to prove that the protobuf reader fed
# the Petals handler rather than only completing the lower-level frame parse.
_original_rpc_inference_with_trace = TransformerConnectionHandler.rpc_inference

async def _matrixflow_traced_rpc_inference_with_requests(
    self,
    requests: AsyncIterator[runtime_pb2.ExpertRequest],
    context: P2PContext,
) -> AsyncIterator[runtime_pb2.ExpertResponse]:
    async def traced_requests() -> AsyncIterator[runtime_pb2.ExpertRequest]:
        async for request in requests:
            print(
                f"MFC_SERVER_HANDLER_REQUEST=DELIVERED uid={request.uid!r} "
                f"tensors={len(request.tensors)} metadata_bytes={len(request.metadata)}",
                flush=True,
            )
            yield request
    async for response in _original_rpc_inference_with_trace(self, traced_requests(), context):
        yield response

TransformerConnectionHandler.rpc_inference = _matrixflow_traced_rpc_inference_with_requests

# Keep the original Petals Server implementation and model RPCs. Only replace
# the DHT constructor so its libp2p transport joins public IPFS before using
# the provided Petals initial_peers for Hivemind model-block discovery.
petals_server_module.DHT = MatrixFlowIPFSDHT

from petals.cli.run_server import main


if __name__ == "__main__":
    print("MFC_SERVER_RPC_INFERENCE_TRACE=INSTALLED", flush=True)
    print("MFC_SERVER_P2P_STREAM_TRACE=INSTALLED", flush=True)
    main()
