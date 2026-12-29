#!/usr/bin/env python3
"""Focused parser tests for MatrixFlow's Slurm benchmark output."""
from unittest.mock import patch

from slurm_overlay import parse, benchmark_iterations_per_segment, is_controller_ready


serial = """RESULT 0 0000000000000001
RESULT 1 0000000000000002
RESULT 2 0000000000000003
RESULT 3 0000000000000004
TASK_TIME 0 987654321
"""
hashes, timings = parse(serial)
assert set(hashes) == {0, 1, 2, 3}
assert timings == {0: 987654321}

parallel = """RESULT 2 0000000000000003
TASK_TIME 2 200000000
RESULT 0 0000000000000001
TASK_TIME 0 210000000
RESULT 3 0000000000000004
TASK_TIME 3 190000000
RESULT 1 0000000000000002
TASK_TIME 1 205000000
"""
hashes, timings = parse(parallel)
assert set(hashes) == {0, 1, 2, 3}
assert set(timings) == {0, 1, 2, 3}
assert max(timings.values()) == 210000000

try:
    parse("RESULT 0 0000000000000001\n")
except AssertionError:
    pass
else:
    raise AssertionError("parser accepted incomplete results")

print("SLURM_OVERLAY_PARSER_TESTS_PASS")

with patch.dict("os.environ", {}, clear=True):
    assert benchmark_iterations_per_segment() == 30_000_000

with patch.dict("os.environ", {"MATRIXFLOW_SLURM_ITERATIONS_PER_SEGMENT": "3000000000"}):
    assert benchmark_iterations_per_segment() == 3_000_000_000

for invalid in ("0", "-1", "10000000001", "not-a-number"):
    with patch.dict("os.environ", {"MATRIXFLOW_SLURM_ITERATIONS_PER_SEGMENT": invalid}):
        try:
            benchmark_iterations_per_segment()
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid benchmark iteration count: " + invalid)

print("SLURM_OVERLAY_ITERATION_CONFIG_TESTS_PASS")

assert is_controller_ready("controller_ready")
assert is_controller_ready("done")
assert not is_controller_ready("starting")
assert not is_controller_ready("failed:slurmctld failed")
assert not is_controller_ready(None)

print("SLURM_OVERLAY_CONTROLLER_READY_BARRIER_TESTS_PASS")

