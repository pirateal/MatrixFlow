#!/usr/bin/env python3
"""MVTCP v1 packet envelope and deterministic overlay route lookup.

This is an M1 packet-plane primitive, not a TUN adapter or live IP tunnel.
The authenticated MFC1 session remains responsible for peer identity and
transport security; this module validates packet structure and route policy.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import struct
from dataclasses import dataclass
from typing import Iterable

MAGIC = b"MVT1"
VERSION = 1
MAX_PACKET_BYTES = 256 * 1024
# magic, version, address family, IP protocol, hop limit, packet id, payload length
FIXED_HEADER = struct.Struct("!4sBBBBQI")
DIGEST_BYTES = 32

BATCH_MAGIC = b"MVB1"
BATCH_HEADER = struct.Struct("!4sH")
BATCH_LENGTH = struct.Struct("!I")
MAX_BATCH_PACKETS = 32



class PacketError(ValueError):
    """Malformed or policy-invalid MVTCP packet."""


@dataclass(frozen=True)
class Packet:
    source: ipaddress.IPv4Address | ipaddress.IPv6Address
    destination: ipaddress.IPv4Address | ipaddress.IPv6Address
    protocol: int
    hop_limit: int
    packet_id: int
    payload: bytes


def encode_packet(packet: Packet, max_packet_bytes: int = MAX_PACKET_BYTES) -> bytes:
    if not isinstance(packet, Packet):
        raise PacketError("packet must be a Packet")
    if packet.source.version != packet.destination.version:
        raise PacketError("source and destination address families differ")
    if not 0 <= packet.protocol <= 255:
        raise PacketError("IP protocol must be between 0 and 255")
    if not 1 <= packet.hop_limit <= 255:
        raise PacketError("hop limit must be between 1 and 255")
    if not 0 <= packet.packet_id <= 0xFFFFFFFFFFFFFFFF:
        raise PacketError("packet_id must be an unsigned 64-bit integer")
    if not isinstance(packet.payload, bytes):
        raise PacketError("payload must be bytes")
    if len(packet.payload) > max_packet_bytes:
        raise PacketError("packet payload exceeds configured limit")

    family = packet.source.version
    addresses = packet.source.packed + packet.destination.packed
    header = FIXED_HEADER.pack(
        MAGIC, VERSION, family, packet.protocol, packet.hop_limit,
        packet.packet_id, len(packet.payload),
    ) + addresses
    body = header + packet.payload
    return body + hashlib.sha256(body).digest()


def decode_packet(frame: bytes, max_packet_bytes: int = MAX_PACKET_BYTES) -> Packet:
    if not isinstance(frame, bytes):
        raise PacketError("frame must be bytes")
    if len(frame) < FIXED_HEADER.size + 8 + DIGEST_BYTES:
        raise PacketError("frame is too short")
    magic, version, family, protocol, hop_limit, packet_id, payload_len = (
        FIXED_HEADER.unpack_from(frame)
    )
    if magic != MAGIC or version != VERSION:
        raise PacketError("unsupported MVTCP frame")
    if family not in (4, 6):
        raise PacketError("unsupported address family")
    address_bytes = 4 if family == 4 else 16
    header_end = FIXED_HEADER.size + address_bytes * 2
    if len(frame) < header_end + DIGEST_BYTES:
        raise PacketError("truncated address header")
    if not 1 <= hop_limit <= 255:
        raise PacketError("invalid hop limit")
    if payload_len > max_packet_bytes:
        raise PacketError("packet payload exceeds configured limit")
    expected_len = header_end + payload_len + DIGEST_BYTES
    if len(frame) != expected_len:
        raise PacketError("frame length does not match payload length")

    body, supplied_digest = frame[:-DIGEST_BYTES], frame[-DIGEST_BYTES:]
    actual_digest = hashlib.sha256(body).digest()
    if not hmac.compare_digest(supplied_digest, actual_digest):
        raise PacketError("packet checksum mismatch")

    source = ipaddress.ip_address(frame[FIXED_HEADER.size:FIXED_HEADER.size + address_bytes])
    destination = ipaddress.ip_address(
        frame[FIXED_HEADER.size + address_bytes:header_end]
    )
    payload = frame[header_end:-DIGEST_BYTES]
    return Packet(source, destination, protocol, hop_limit, packet_id, payload)



def encode_packet_batch(
    frames: Iterable[bytes],
    max_batch_bytes: int = MAX_PACKET_BYTES,
) -> bytes:
    """Pack several complete MVT1 frames into one bounded MVB1 relay payload."""
    items = list(frames)
    if not items or len(items) > MAX_BATCH_PACKETS:
        raise PacketError("batch packet count is outside the supported range")
    output = bytearray(BATCH_HEADER.pack(BATCH_MAGIC, len(items)))
    for frame in items:
        if not isinstance(frame, bytes) or not frame:
            raise PacketError("batch entries must be non-empty byte frames")
        if len(frame) > MAX_PACKET_BYTES:
            raise PacketError("batch entry exceeds the packet limit")
        output.extend(BATCH_LENGTH.pack(len(frame)))
        output.extend(frame)
        if len(output) > max_batch_bytes:
            raise PacketError("encoded packet batch exceeds configured limit")
    return bytes(output)


def decode_packet_batch(
    frame: bytes,
    max_batch_bytes: int = MAX_PACKET_BYTES,
) -> tuple[bytes, ...]:
    """Decode a bounded MVB1 batch without altering its enclosed MVT1 frames."""
    if not isinstance(frame, bytes):
        raise PacketError("batch frame must be bytes")
    if len(frame) < BATCH_HEADER.size or len(frame) > max_batch_bytes:
        raise PacketError("batch frame length is outside the configured limit")
    magic, count = BATCH_HEADER.unpack_from(frame)
    if magic != BATCH_MAGIC:
        raise PacketError("unsupported MVTCP batch frame")
    if not 1 <= count <= MAX_BATCH_PACKETS:
        raise PacketError("batch packet count is outside the supported range")
    offset = BATCH_HEADER.size
    packets = []
    for _ in range(count):
        if len(frame) - offset < BATCH_LENGTH.size:
            raise PacketError("truncated batch entry length")
        length = BATCH_LENGTH.unpack_from(frame, offset)[0]
        offset += BATCH_LENGTH.size
        if length == 0 or length > MAX_PACKET_BYTES:
            raise PacketError("batch entry length is outside the packet limit")
        end = offset + length
        if end > len(frame):
            raise PacketError("truncated batch entry")
        packets.append(frame[offset:end])
        offset = end
    if offset != len(frame):
        raise PacketError("batch contains trailing bytes")
    return tuple(packets)


@dataclass(frozen=True)
class Route:
    network: ipaddress.IPv4Network | ipaddress.IPv6Network
    node_id: str


class OverlayRouter:
    """Longest-prefix route lookup with per-node source-prefix anti-spoofing."""

    def __init__(self) -> None:
        self._routes: list[Route] = []
        self._source_prefixes: dict[str, tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]] = {}

    def bind_node(self, node_id: str, source_prefixes: Iterable[str]) -> None:
        if not isinstance(node_id, str) or not node_id or len(node_id) > 64:
            raise PacketError("invalid node identity")
        prefixes = tuple(ipaddress.ip_network(value, strict=False) for value in source_prefixes)
        if not prefixes:
            raise PacketError("each node must have at least one source prefix")
        self._source_prefixes[node_id] = prefixes

    def add_route(self, network: str, node_id: str) -> None:
        if node_id not in self._source_prefixes:
            raise PacketError("route target must be a bound node")
        parsed = ipaddress.ip_network(network, strict=False)
        for route in self._routes:
            if route.network == parsed:
                raise PacketError("duplicate route prefix")
        self._routes.append(Route(parsed, node_id))
        self._routes.sort(key=lambda route: route.network.prefixlen, reverse=True)

    def route(self, authenticated_node: str, packet: Packet) -> str:
        prefixes = self._source_prefixes.get(authenticated_node)
        if prefixes is None:
            raise PacketError("unknown authenticated node")
        if not any(packet.source.version == p.version and packet.source in p for p in prefixes):
            raise PacketError("source address is not assigned to authenticated node")
        for route in self._routes:
            if packet.destination.version == route.network.version and packet.destination in route.network:
                if packet.hop_limit <= 1:
                    raise PacketError("hop limit exhausted")
                if route.node_id == authenticated_node:
                    raise PacketError("route resolves back to source node")
                return route.node_id
        raise PacketError("no route for destination")
