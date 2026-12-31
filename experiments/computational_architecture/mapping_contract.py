"""Explicit, opt-in mappings between declared MatrixFlow kernel domains.

Mappings are separate from kernels: no registry operation performs implicit
coercion. Property declarations are validated and executable inverse mappings
are required whenever inverse_available is claimed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class MappingProperties:
    bijective: bool
    injective: bool
    surjective: bool
    lossy: bool
    inverse_available: bool


@dataclass(frozen=True)
class MappingDescriptor:
    mapping_id: str
    source_domain: str
    destination_domain: str
    version: str
    properties: MappingProperties


MappingFunction = Callable[[bytes], bytes]


@dataclass(frozen=True)
class MappingRegistration:
    descriptor: MappingDescriptor
    forward: MappingFunction
    inverse: MappingFunction | None


def validate_mapping_descriptor(descriptor: MappingDescriptor) -> None:
    for name in ("mapping_id", "source_domain", "destination_domain", "version"):
        value = getattr(descriptor, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    p = descriptor.properties
    for name in ("bijective", "injective", "surjective", "lossy", "inverse_available"):
        if type(getattr(p, name)) is not bool:
            raise TypeError(f"mapping property {name} must be boolean")
    if p.bijective != (p.injective and p.surjective):
        raise ValueError("bijective must agree with injective and surjective")
    if p.lossy and p.injective:
        raise ValueError("a lossy mapping must declare non-injectivity")
    if p.bijective and p.lossy:
        raise ValueError("a bijective mapping cannot be declared lossy")


class MappingRegistry:
    """Explicit mapping registry; domains are never converted implicitly."""

    def __init__(self) -> None:
        self._mappings: dict[str, MappingRegistration] = {}

    def register(
        self,
        descriptor: MappingDescriptor,
        forward: MappingFunction,
        inverse: MappingFunction | None = None,
    ) -> None:
        validate_mapping_descriptor(descriptor)
        if descriptor.mapping_id in self._mappings:
            raise ValueError(f"mapping already registered: {descriptor.mapping_id}")
        if not callable(forward):
            raise TypeError("forward mapping must be callable")
        if descriptor.properties.inverse_available:
            if not callable(inverse):
                raise ValueError("inverse_available requires an executable inverse")
        elif inverse is not None:
            raise ValueError("inverse function supplied but inverse_available is false")
        self._mappings[descriptor.mapping_id] = MappingRegistration(
            descriptor, forward, inverse,
        )

    def describe(self, mapping_id: str) -> MappingDescriptor:
        try:
            return self._mappings[mapping_id].descriptor
        except KeyError as exc:
            raise KeyError(f"unknown mapping: {mapping_id}") from exc

    @staticmethod
    def _apply(function: MappingFunction, payload: bytes, direction: str) -> bytes:
        if not isinstance(payload, bytes):
            raise TypeError("mapping payload must be bytes")
        result = function(payload)
        if not isinstance(result, bytes):
            raise TypeError(f"{direction} mapping must return bytes")
        return result

    def map(self, mapping_id: str, payload: bytes) -> bytes:
        try:
            registration = self._mappings[mapping_id]
        except KeyError as exc:
            raise KeyError(f"unknown mapping: {mapping_id}") from exc
        return self._apply(registration.forward, payload, "forward")

    def invert(self, mapping_id: str, payload: bytes) -> bytes:
        try:
            registration = self._mappings[mapping_id]
        except KeyError as exc:
            raise KeyError(f"unknown mapping: {mapping_id}") from exc
        if registration.inverse is None:
            raise ValueError(f"mapping has no inverse: {mapping_id}")
        return self._apply(registration.inverse, payload, "inverse")

    @property
    def mapping_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._mappings))
