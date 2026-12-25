"""A deterministic 4x4 recurrent FP4 logic lattice.

This is a software reference demonstrator, not an RTL or silicon claim.
Each cell executes one 16-lane E2M1 dot product per step. Five lanes carry
the local cross-neighbour stencil; eleven lanes are zero. The rounded FP4
result is retained as the cell's state for the next step.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from matrixflow_fp4_dot16_reference import dot16

GRID_W = 4
GRID_H = 4
CELL_COUNT = GRID_W * GRID_H
ZERO = 0x0

# E2M1: +1.0, +0.5 and -0.5. The opposing lateral weights make the
# transformation direction-sensitive rather than a symmetric blur.
WEIGHTS = (0x2, 0x9, 0x1, 0x9, 0x1) + (ZERO,) * 11


@dataclass(frozen=True)
class StepMetrics:
    dot_products: int
    lane_multiply_slots: int
    active_lane_products: int
    local_state_reads: int
    external_state_reads: int
    external_state_writes: int


@dataclass(frozen=True)
class StepResult:
    state: tuple[int, ...]
    metrics: StepMetrics


@dataclass
class NeuralLogicLattice:
    """4x4 FP4 recurrent lattice with clamped boundaries and local state."""

    state: list[int]

    def __post_init__(self) -> None:
        if len(self.state) != CELL_COUNT:
            raise ValueError(f"state must contain exactly {CELL_COUNT} FP4 codes")
        if any(not isinstance(code, int) or not 0 <= code < 16 for code in self.state):
            raise ValueError("every state value must be a four-bit E2M1 code")
        self.state = list(self.state)

    @staticmethod
    def _index(x: int, y: int) -> int:
        return y * GRID_W + x

    def _neighbour(self, x: int, y: int, dx: int, dy: int, centre: int) -> int:
        nx, ny = x + dx, y + dy
        if nx < 0 or nx >= GRID_W or ny < 0 or ny >= GRID_H:
            return centre
        return self.state[self._index(nx, ny)]

    def step(self) -> StepResult:
        """Compute one full step from the old bank into a new bank."""
        old = self.state
        new: list[int] = [ZERO] * CELL_COUNT

        for y in range(GRID_H):
            for x in range(GRID_W):
                index = self._index(x, y)
                centre = old[index]
                lanes = (
                    centre,
                    self._neighbour(x, y, -1, 0, centre),
                    self._neighbour(x, y, 1, 0, centre),
                    self._neighbour(x, y, 0, -1, centre),
                    self._neighbour(x, y, 0, 1, centre),
                ) + (ZERO,) * 11
                new[index] = dot16(lanes, WEIGHTS).fp4_result

        # Bank swap: no cell reads a partially updated neighbour.
        self.state = new
        return StepResult(
            tuple(new),
            StepMetrics(
                dot_products=CELL_COUNT,
                lane_multiply_slots=CELL_COUNT * 16,
                active_lane_products=CELL_COUNT * 5,
                local_state_reads=CELL_COUNT * 5,
                external_state_reads=0,
                external_state_writes=0,
            ),
        )

    def run(self, steps: int) -> tuple[StepResult, ...]:
        if not isinstance(steps, int) or not 1 <= steps <= 256:
            raise ValueError("steps must be an integer from 1 to 256")
        return tuple(self.step() for _ in range(steps))


def format_grid(state: Iterable[int]) -> str:
    values = list(state)
    if len(values) != CELL_COUNT:
        raise ValueError(f"grid must contain exactly {CELL_COUNT} values")
    return "\n".join(
        " ".join(f"{values[y * GRID_W + x]:X}" for x in range(GRID_W))
        for y in range(GRID_H)
    )


def run_demo(steps: int = 8) -> tuple[NeuralLogicLattice, tuple[StepResult, ...]]:
    # Sparse asymmetric seed: one strong positive cell and a smaller
    # offset perturbation, to expose directional feedback.
    initial = [ZERO] * CELL_COUNT
    initial[5] = 0x4  # +2.0
    initial[10] = 0x2  # +1.0
    lattice = NeuralLogicLattice(initial)
    return lattice, lattice.run(steps)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    machine, results = run_demo(args.steps)
    print("MatrixFlow 4x4 recurrent FP4 neural-logic demonstrator")
    print(f"steps={len(results)} cells={CELL_COUNT} PEs={CELL_COUNT}")
    print("Initial FP4-code grid:")
    initial = [ZERO] * CELL_COUNT
    initial[5], initial[10] = 0x4, 0x2
    print(format_grid(initial))
    print("Final FP4-code grid:")
    print(format_grid(machine.state))
    total_products = sum(r.metrics.active_lane_products for r in results)
    total_slots = sum(r.metrics.lane_multiply_slots for r in results)
    print(f"dot_products={CELL_COUNT * len(results)}")
    print(f"active_lane_products={total_products} / lane_slots={total_slots}")
    print(f"external_state_reads_between_steps={sum(r.metrics.external_state_reads for r in results)}")
    print("Note: software reference only; hardware mapping and performance remain to be measured.")
