"""Cycle-independent reference model for a resident MatrixFlow thermal job.

This models the intended double-buffer contract using the exact existing FP4
oracle. It is not an RTL simulator and does not claim hardware residency.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from matrixflow_thermal_diffusion import build_step_cases, GRID_W, GRID_H


@dataclass(frozen=True)
class ResidentMetrics:
    steps_requested: int
    steps_completed: int
    initial_state_loads: int
    inter_step_external_reads: int
    final_state_readbacks: int
    internal_cell_updates: int


class ResidentThermalReference:
    """Double-buffered multi-step state machine for the 4x3 FP4 workload."""

    def __init__(self, initial_state: Sequence[float]):
        if len(initial_state) != GRID_W * GRID_H:
            raise ValueError("resident thermal reference requires exactly 12 cells")
        self._banks = [list(initial_state), [0.0] * len(initial_state)]
        self._active = 0
        self._busy = False
        self._done = False
        self._steps_requested = 0
        self._steps_completed = 0
        self._initial_state_loads = 0
        self._inter_step_external_reads = 0
        self._final_state_readbacks = 0
        self._internal_cell_updates = 0

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def done(self) -> bool:
        return self._done

    def start(self, step_count: int) -> None:
        if self._busy:
            raise RuntimeError("resident thermal job is already busy")
        if step_count < 1 or step_count > 32:
            raise ValueError("step_count must be in [1, 32]")
        self._busy = True
        self._done = False
        self._steps_requested = step_count
        self._steps_completed = 0
        self._initial_state_loads += 1

    def run(self) -> list[float]:
        if not self._busy:
            raise RuntimeError("start must be accepted before run")
        while self._steps_completed < self._steps_requested:
            source = self._banks[self._active]
            destination = self._banks[1 - self._active]
            cases, next_state = build_step_cases(source)
            if len(cases) != GRID_W * GRID_H:
                raise AssertionError("every cell must be updated exactly once")
            destination[:] = next_state
            self._internal_cell_updates += len(cases)
            # A bank swap is the timestep commit point; no host state transfer.
            self._active = 1 - self._active
            self._steps_completed += 1
        self._busy = False
        self._done = True
        return list(self._banks[self._active])

    def read_final_state(self) -> list[float]:
        if not self._done:
            raise RuntimeError("final state is available only after completion")
        self._final_state_readbacks += 1
        return list(self._banks[self._active])

    def metrics(self) -> ResidentMetrics:
        return ResidentMetrics(
            steps_requested=self._steps_requested,
            steps_completed=self._steps_completed,
            initial_state_loads=self._initial_state_loads,
            inter_step_external_reads=self._inter_step_external_reads,
            final_state_readbacks=self._final_state_readbacks,
            internal_cell_updates=self._internal_cell_updates,
        )
