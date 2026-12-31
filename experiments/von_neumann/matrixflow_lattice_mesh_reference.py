"""Independent reference model for rectangular MatrixFlow lattice meshes."""
from __future__ import annotations

from dataclasses import dataclass

SBOX: tuple[int, ...] = (
    0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
    0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2,
)


@dataclass(frozen=True)
class MeshResult:
    states: tuple[int, ...]
    work_updates: int
    changed_nodes: tuple[int, ...]


def mesh_neighbours(grid_w: int, grid_h: int) -> tuple[tuple[int, ...], ...]:
    """Return cardinal fine-cell links plus one all-to-all coarse parent."""
    if grid_w < 1 or grid_h < 1:
        raise ValueError("grid dimensions must be positive")
    fine_count = grid_w * grid_h
    node_count = fine_count + 1
    neighbours: list[tuple[int, ...]] = []

    for node in range(fine_count):
        x = node % grid_w
        y = node // grid_w
        linked: list[int] = []
        if x > 0:
            linked.append(node - 1)
        if x < grid_w - 1:
            linked.append(node + 1)
        if y > 0:
            linked.append(node - grid_w)
        if y < grid_h - 1:
            linked.append(node + grid_w)
        linked.append(fine_count)
        neighbours.append(tuple(sorted(linked)))

    neighbours.append(tuple(range(fine_count)))
    assert len(neighbours) == node_count
    return tuple(neighbours)


def run_mesh_reference(
    grid_w: int,
    grid_h: int,
    seed_node: int,
    drive_value: int,
    max_updates: int = 4096,
) -> MeshResult:
    """Run deterministic lowest-node-first event updates until quiescence."""
    neighbours = mesh_neighbours(grid_w, grid_h)
    node_count = len(neighbours)
    if not 0 <= seed_node < node_count:
        raise ValueError(f"seed_node must be in [0, {node_count - 1}]")
    if not 0 <= drive_value < 16:
        raise ValueError("drive_value must be in [0, 15]")
    if max_updates < 1:
        raise ValueError("max_updates must be positive")

    states = [0] * node_count
    drive = [0] * node_count
    drive[seed_node] = drive_value
    links = tuple(sum(1 << item for item in group) for group in neighbours)
    pending = 1 << seed_node
    changed_nodes: list[int] = []
    updates = 0

    while pending:
        if updates >= max_updates:
            raise RuntimeError("mesh failed to quiesce within the update budget")
        least_bit = pending & -pending
        node = least_bit.bit_length() - 1
        pending &= ~least_bit
        updates += 1

        neighbour_mix = 0
        for neighbour in neighbours[node]:
            neighbour_mix ^= states[neighbour]

        lookup_index = (drive[node] ^ neighbour_mix ^ node) & 0xF
        next_state = states[node] | SBOX[lookup_index]
        drive[node] = 0

        if next_state != states[node]:
            states[node] = next_state
            changed_nodes.append(node)
            pending |= links[node]

    return MeshResult(tuple(states), updates, tuple(changed_nodes))
