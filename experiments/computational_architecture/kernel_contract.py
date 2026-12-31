"""Transport-neutral MatrixFlow kernel invocation contract, version 1.0."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

SUPPORTED_CONTRACT_VERSION = "1.0"


@dataclass(frozen=True)
class KernelInvocation:
    invocation_id: str
    kernel_id: str
    contract_version: str
    kernel_version: str
    parameters: Mapping[str, int]
    input_payload: Mapping[str, bytes]


@dataclass(frozen=True)
class KernelResult:
    invocation_id: str
    kernel_id: str
    contract_version: str
    kernel_version: str
    implementation_id: str
    output_payload: Mapping[str, bytes]
    status: str
    metadata: Mapping[str, str]


def validate_descriptor(descriptor: Mapping) -> None:
    required = {
        "contract_version", "kernel_id", "kernel_version", "state_domain",
        "topology", "operator", "execution_model", "serialization",
        "fixtures", "implementations",
    }
    missing = required.difference(descriptor)
    if missing:
        raise ValueError(f"descriptor missing fields: {sorted(missing)}")
    if descriptor["contract_version"] != SUPPORTED_CONTRACT_VERSION:
        raise ValueError("unsupported kernel contract version")
    for field in ("kernel_id", "kernel_version"):
        if not isinstance(descriptor[field], str) or not descriptor[field].strip():
            raise ValueError(f"descriptor {field} must be a non-empty string")
    if not isinstance(descriptor["state_domain"], Mapping):
        raise ValueError("state_domain must be an object")
    if not isinstance(descriptor["topology"], Mapping):
        raise ValueError("topology must be an object")
    if not isinstance(descriptor["operator"], Mapping):
        raise ValueError("operator must be an object")
    if not isinstance(descriptor["execution_model"], Mapping):
        raise ValueError("execution_model must be an object")
    if not isinstance(descriptor["serialization"], Mapping):
        raise ValueError("serialization must be an object")
    if not isinstance(descriptor["fixtures"], list) or not descriptor["fixtures"]:
        raise ValueError("descriptor must declare at least one fixture")
    if not isinstance(descriptor["implementations"], list) or not descriptor["implementations"]:
        raise ValueError("descriptor must declare at least one implementation")


def validate_invocation(invocation: KernelInvocation, descriptor: Mapping) -> None:
    validate_descriptor(descriptor)
    if invocation.contract_version != SUPPORTED_CONTRACT_VERSION:
        raise ValueError("unsupported kernel contract version")
    if not invocation.invocation_id:
        raise ValueError("invocation_id must be non-empty")
    if invocation.kernel_id != descriptor["kernel_id"]:
        raise ValueError("invocation kernel_id does not match descriptor")
    if invocation.contract_version != descriptor["contract_version"]:
        raise ValueError("invocation contract_version does not match descriptor")
    if invocation.kernel_version != descriptor["kernel_version"]:
        raise ValueError("invocation kernel_version does not match descriptor")
    if not isinstance(invocation.parameters, Mapping):
        raise ValueError("parameters must be a mapping")
    if not isinstance(invocation.input_payload, Mapping):
        raise ValueError("input_payload must be a mapping")
    if any(not isinstance(value, bytes) for value in invocation.input_payload.values()):
        raise ValueError("input payload values must be canonical byte strings")
