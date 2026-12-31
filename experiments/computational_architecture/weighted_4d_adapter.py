"""First native invocation adapter for the weighted 4D GF(16) reference."""
from __future__ import annotations

from typing import Mapping

from kernel_contract import (
    KernelInvocation, KernelResult, validate_invocation,
)
from weighted_4d_reference import run_weighted_4d_reference

KERNEL_ID = "matrixflow.weighted-4d-gf16-lattice"
IMPLEMENTATION_ID = "python-global-coordinate-reference"


def execute_weighted_4d_invocation(
    invocation: KernelInvocation, descriptor: Mapping,
) -> KernelResult:
    """Validate and execute one canonical byte-per-symbol invocation."""
    validate_invocation(invocation, descriptor)
    if invocation.kernel_id != KERNEL_ID:
        raise ValueError("unsupported kernel for weighted 4D adapter")
    if set(invocation.parameters) != {"tiles_per_axis", "iterations"}:
        raise ValueError("parameters must contain tiles_per_axis and iterations")
    if set(invocation.input_payload) != {"state", "input"}:
        raise ValueError("input_payload must contain state and input byte strings")

    side = invocation.parameters["tiles_per_axis"]
    iterations = invocation.parameters["iterations"]
    if not isinstance(side, int) or not isinstance(iterations, int):
        raise ValueError("tiles_per_axis and iterations must be integers")
    if side < 2 or iterations < 0:
        raise ValueError("tiles_per_axis must be >= 2 and iterations must be >= 0")

    state_bytes = invocation.input_payload["state"]
    input_bytes = invocation.input_payload["input"]
    output = run_weighted_4d_reference(state_bytes, input_bytes, side, iterations)
    return KernelResult(
        invocation_id=invocation.invocation_id,
        kernel_id=invocation.kernel_id,
        contract_version=invocation.contract_version,
        kernel_version=invocation.kernel_version,
        implementation_id=IMPLEMENTATION_ID,
        output_payload={"state": bytes(output)},
        status="success",
        metadata={
            "tiles_per_axis": str(side),
            "iterations": str(iterations),
            "node_count": str(len(output)),
            "state_encoding": "one-byte-per-GF16-symbol",
        },
    )
