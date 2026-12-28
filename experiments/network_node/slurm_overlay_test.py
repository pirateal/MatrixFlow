#!/usr/bin/env python3
"""Focused parser tests for MatrixFlow's Slurm benchmark output."""
from slurm_overlay import parse

serial = """RESULT 0 0000000000000001
RESULT 1 0000000000000002
RESULT 2 0000000000000003
RESULT 3 0000000000000004
TASK_TIME 0 987654321
"""
hashes, timings = parse(serial)
assert set(hashes) == set(range(7))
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
