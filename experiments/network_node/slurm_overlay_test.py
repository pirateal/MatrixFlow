#!/usr/bin/env python3
"""Focused parser tests for MatrixFlow's seven-node FP64 benchmark."""
from slurm_overlay import parse

serial = """RESULT 0 0000000000000001\nRESULT 1 0000000000000002\nRESULT 2 0000000000000003\nRESULT 3 0000000000000004\nRESULT 4 0000000000000005\nRESULT 5 0000000000000006\nRESULT 6 0000000000000007
TASK_TIME 0 987654321
"""
hashes, timings = parse(serial)
assert set(hashes) == set(range(7))
assert timings == {0: 987654321}

parallel = """RESULT 0 0000000000000001\nTASK_TIME 0 200000000\nRESULT 1 0000000000000002\nTASK_TIME 1 201000000\nRESULT 2 0000000000000003\nTASK_TIME 2 202000000\nRESULT 3 0000000000000004\nTASK_TIME 3 203000000\nRESULT 4 0000000000000005\nTASK_TIME 4 204000000\nRESULT 5 0000000000000006\nTASK_TIME 5 205000000\nRESULT 6 0000000000000007\nTASK_TIME 6 206000000
"""
hashes, timings = parse(parallel)
assert set(hashes) == set(range(7))
assert set(timings) == set(range(7))
assert max(timings.values()) == 206000000

try:
    parse("RESULT 0 0000000000000001\\n")
except AssertionError:
    pass
else:
    raise AssertionError("parser accepted incomplete results")

print("SLURM_SEVEN_NODE_FP64_PARSER_TESTS_PASS")
