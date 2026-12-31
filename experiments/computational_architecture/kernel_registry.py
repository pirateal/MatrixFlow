"""Explicit local registry/dispatcher for independently defined MatrixFlow kernels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from kernel_contract import (
    KernelInvocation, KernelResult, validate_descriptor, validate_invocation,
)


KernelExecutor = Callable[[KernelInvocation, Mapping], KernelResult]


@dataclass(frozen=True)
class KernelRegistration:
    descriptor: Mapping
    executor: KernelExecutor


class KernelRegistry:
    """A deliberately explicit registry; it does not load arbitrary plugins."""

    def __init__(self) -> None:
        self._registrations: dict[str, KernelRegistration] = {}

    def register(self, descriptor: Mapping, executor: KernelExecutor) -> None:
        validate_descriptor(descriptor)
        kernel_id = descriptor["kernel_id"]
        if kernel_id in self._registrations:
            raise ValueError(f"kernel already registered: {kernel_id}")
        if not callable(executor):
            raise TypeError("kernel executor must be callable")
        self._registrations[kernel_id] = KernelRegistration(
            descriptor=dict(descriptor), executor=executor,
        )

    def describe(self, kernel_id: str) -> Mapping:
        try:
            return dict(self._registrations[kernel_id].descriptor)
        except KeyError as exc:
            raise KeyError(f"unknown kernel: {kernel_id}") from exc

    def execute(self, invocation: KernelInvocation) -> KernelResult:
        try:
            registration = self._registrations[invocation.kernel_id]
        except KeyError as exc:
            raise KeyError(f"unknown kernel: {invocation.kernel_id}") from exc
        validate_invocation(invocation, registration.descriptor)
        result = registration.executor(invocation, registration.descriptor)
        if result.invocation_id != invocation.invocation_id:
            raise ValueError("kernel result invocation_id mismatch")
        if result.kernel_id != invocation.kernel_id:
            raise ValueError("kernel result kernel_id mismatch")
        if result.contract_version != invocation.contract_version:
            raise ValueError("kernel result contract_version mismatch")
        if result.kernel_version != invocation.kernel_version:
            raise ValueError("kernel result kernel_version mismatch")
        if result.status != "success":
            raise RuntimeError(f"kernel execution failed: {result.status}")
        return result

    @property
    def kernel_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._registrations))
