"""Canonical JSON/base64 wire encoding for MatrixFlow kernel envelopes."""
from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from kernel_contract import KernelInvocation, KernelResult

INVOCATION_SCHEMA = "matrixflow.kernel.invocation.v1"
RESULT_SCHEMA = "matrixflow.kernel.result.v1"


def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def encode_invocation(invocation: KernelInvocation) -> bytes:
    value = {
        "schema": INVOCATION_SCHEMA,
        "invocation_id": invocation.invocation_id,
        "kernel_id": invocation.kernel_id,
        "contract_version": invocation.contract_version,
        "kernel_version": invocation.kernel_version,
        "parameters": dict(invocation.parameters),
        "input_payload": {
            key: base64.b64encode(payload).decode("ascii")
            for key, payload in invocation.input_payload.items()
        },
    }
    return _canonical_json(value)


def decode_invocation(wire: bytes) -> KernelInvocation:
    try:
        value = json.loads(wire.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid invocation wire JSON") from exc
    required = {
        "schema", "invocation_id", "kernel_id", "contract_version",
        "kernel_version", "parameters", "input_payload",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("invocation wire fields do not match schema")
    if value["schema"] != INVOCATION_SCHEMA:
        raise ValueError("unsupported invocation wire schema")
    if not isinstance(value["parameters"], dict) or not isinstance(value["input_payload"], dict):
        raise ValueError("invocation parameters and input_payload must be objects")
    try:
        payload = {
            key: base64.b64decode(encoded, validate=True)
            for key, encoded in value["input_payload"].items()
            if isinstance(key, str) and isinstance(encoded, str)
        }
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 input payload") from exc
    if len(payload) != len(value["input_payload"]):
        raise ValueError("input payload keys and values must be strings")
    return KernelInvocation(
        invocation_id=value["invocation_id"],
        kernel_id=value["kernel_id"],
        contract_version=value["contract_version"],
        kernel_version=value["kernel_version"],
        parameters=value["parameters"],
        input_payload=payload,
    )


def encode_result(result: KernelResult) -> bytes:
    value = {
        "schema": RESULT_SCHEMA,
        "invocation_id": result.invocation_id,
        "kernel_id": result.kernel_id,
        "contract_version": result.contract_version,
        "kernel_version": result.kernel_version,
        "implementation_id": result.implementation_id,
        "output_payload": {
            key: base64.b64encode(payload).decode("ascii")
            for key, payload in result.output_payload.items()
        },
        "status": result.status,
        "metadata": dict(result.metadata),
    }
    return _canonical_json(value)


def decode_result(wire: bytes) -> KernelResult:
    try:
        value = json.loads(wire.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid result wire JSON") from exc
    required = {
        "schema", "invocation_id", "kernel_id", "contract_version",
        "kernel_version", "implementation_id", "output_payload",
        "status", "metadata",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("result wire fields do not match schema")
    if value["schema"] != RESULT_SCHEMA:
        raise ValueError("unsupported result wire schema")
    if not isinstance(value["output_payload"], dict) or not isinstance(value["metadata"], dict):
        raise ValueError("result output_payload and metadata must be objects")
    try:
        payload = {
            key: base64.b64decode(encoded, validate=True)
            for key, encoded in value["output_payload"].items()
            if isinstance(key, str) and isinstance(encoded, str)
        }
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 output payload") from exc
    if len(payload) != len(value["output_payload"]):
        raise ValueError("output payload keys and values must be strings")
    return KernelResult(
        invocation_id=value["invocation_id"],
        kernel_id=value["kernel_id"],
        contract_version=value["contract_version"],
        kernel_version=value["kernel_version"],
        implementation_id=value["implementation_id"],
        output_payload=payload,
        status=value["status"],
        metadata=value["metadata"],
    )
