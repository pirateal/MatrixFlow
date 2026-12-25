"""Independent golden model for the five-node MatrixFlow RTL tile.

The four fine cells form a 2x2 lattice and node 4 is their coarse parent.
Values are four-bit symbolic bit sets, not IEEE FP4 floating-point numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

SBOX: tuple[int, ...] = (
    0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
    0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2,
)

NEIGHBOURS: tuple[tuple[int, ...], ...] = (
    (1, 2, 4),
    (0, 3, 4),
    (0, 3, 4),
    (1, 2, 4),
    (0, 1, 2, 3),
)

LINK_MASKS: tuple[int, ...] = tuple(
    sum(1 << node for node in neighbours) for neighbours in NEIGHBOURS
)


@dataclass(frozen=True)
class TileResult:
    states: tuple[int, int, int, int, int]
    work_updates: int
    changed_nodes: tuple[int, ...]


def run_reference(seed_node: int, drive_value: int, max_updates: int = 256) -> TileResult:
    """Run the lowest-ID-first event scheduler to quiescence."""
    if not 0 <= seed_node < 5:
        raise ValueError("seed_node must be in [0, 4]")
    if not 0 <= drive_value < 16:
        raise ValueError("drive_value must be in [0, 15]")
    if max_updates < 1:
        raise ValueError("max_updates must be positive")

    states = [0] * 5
    drive = [0] * 5
    drive[seed_node] = drive_value
    pending = 1 << seed_node
    changed_nodes: list[int] = []
    updates = 0

    while pending:
        if updates >= max_updates:
            raise RuntimeError("reference tile failed to quiesce within update budget")
        least_bit = pending & -pending
        node = least_bit.bit_length() - 1
        pending &= ~least_bit
        updates += 1

        neighbour_mix = 0
        for neighbour in NEIGHBOURS[node]:
            neighbour_mix ^= states[neighbour]

        lookup_index = (drive[node] ^ neighbour_mix ^ node) & 0xF
        candidate = SBOX[lookup_index]
        next_state = states[node] | candidate
        drive[node] = 0

        if next_state != states[node]:
            states[node] = next_state
            changed_nodes.append(node)
            pending |= LINK_MASKS[node]

    return TileResult(
        states=tuple(states),  # type: ignore[arg-type]
        work_updates=updates,
        changed_nodes=tuple(changed_nodes),
    )
