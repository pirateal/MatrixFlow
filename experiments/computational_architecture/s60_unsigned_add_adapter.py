"""First S60 adapter for the generic MatrixFlow kernel invocation contract."""
from __future__ import annotations

from typing import Mapping

from kernel_contract import KernelInvocation, KernelResult, validate_invocation
from s60_unsigned_add import add_digits

KERNEL_ID = "matrixflow.s60.unsigned-positional-add"
IMPLEMENTATION_ID = "python-s60-unsigned-reference"


def execute_s60_add_invocation(
    invocation: KernelInvocation, descriptor: Mapping,
) -> KernelResult:
    validate_invocation(invocation, descriptor)
    if invocation.kernel_id != KERNEL_ID:
        raise ValueError("unsupported kernel for S60 adapter")
    if invocation.parameters:
        raise ValueError("S60 unsigned addition takes no parameters")
    if set(invocation.input_payload) != {"left", "right"}:
        raise ValueError("input_payload must contain left and right digit strings")
    left = invocation.input_payload["left"]
    right = invocation.input_payload["right"]
    if any(digit >= 60 for digit in left) or any(digit >= 60 for digit in right):
        raise ValueError("S60 digit bytes must be in 0..59")
    result = add_digits(left, right)
    return KernelResult(
        invocation_id=invocation.invocation_id,
        kernel_id=invocation.kernel_id,
        contract_version=invocation.contract_version,
        kernel_version=invocation.kernel_version,
        implementation_id=IMPLEMENTATION_ID,
        output_payload={"sum": bytes(result)},
        status="success",
        metadata={
            "operation": "unsigned_base60_add",
            "left_digits": str(len(left)),
            "right_digits": str(len(right)),
            "result_digits": str(len(result)),
            "digit_encoding": "one-byte-base60-msd-first",
        },
    )
