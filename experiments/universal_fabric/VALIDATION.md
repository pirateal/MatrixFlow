# Universal Fabric v1 — initial validation record

Date: 2027-01-02

## Implemented

- 4-bit LUT2 descriptors for all 16 two-input Boolean functions.
- Named-wire combinational circuit graph.
- Event-queue propagation with no global logical clock in the combinational model.
- Reconfiguration by replacing LUT descriptors while retaining the evaluator.
- Flat / multidimensional coordinate metadata.
- Composed full adder and parameterised 8-bit ripple adder.
- Explicit rejection of combinational feedback until state-element semantics are defined.

## Executed CPU validation

The prototype was copied from the feature branch into an isolated local test directory and executed with Python's standard-library unittest runner.

```text
Ran 7 tests in 3.101s
OK
```

Coverage:
- All 16 LUT2 truth tables × all four binary input combinations.
- Full-adder truth table exhaustive over all 8 input combinations.
- 8-bit ripple adder exhaustive over all 65,536 pairs of 8-bit operands (carry-in zero).
- Reconfiguration changes logic behaviour without changing the evaluator.
- Alternate 3D coordinate assignment preserves the circuit's outputs.
- Combinational cycles are rejected.
- Non-binary inputs are rejected.

Demo:
```text
Full adder 1+1+1: {'sum': 1, 'cout': 1}; LUT evaluations: 5
173+91+1=265; nodes=40; evaluations=40
```

## Interpretation

This validates functional circuit construction and reconfiguration in a CPU-executed software model. It does not yet demonstrate FPGA-equivalent physical parallelism, physical cache residency, a cache-speed advantage, sequential-state support, or a performance advantage over native arithmetic.

The coordinate layout is currently metadata; a later native implementation must make placement affect descriptor ordering and memory access, then measure it using repeatable working-set and hardware-counter experiments.


## Native C11 validation

Compiled with GCC using strict diagnostics:

```bash
cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic fabric_native.c -o fabric_native
./fabric_native
```

Observed output:

```text
PASS all 16 LUT2 functions (64 input cases)
PASS full adder exhaustive (8 input cases)
PASS 8-bit adder exhaustive (65,536 operand pairs)
PASS LUT reconfiguration on unchanged evaluator
INFO native nodes=40 packed_LUT_bytes=20 edges=80 evaluations=40
ALL NATIVE FABRIC TESTS PASSED
```

The native implementation uses 16-bit wire identifiers, two 16-bit input
wire identifiers per node, packed 4-bit LUT descriptors (two descriptors per
byte), and a compiled fanout index. The 8-bit ripple adder comprises 40 LUT2
nodes and 80 input-to-node edges.

This validates native C functional correctness for the covered circuits. It
does not yet establish performance superiority, actual cache residency, or
physical parallel execution. The event evaluator currently uses fixed-size
bounded arrays and supports combinational DAGs only.


## Cache and lattice scheduling experiment

See `CACHE_EXPERIMENT.md`. The native cache benchmark compared row-major and anti-diagonal wavefront tile schedules for a 2-D LUT2 DAG up to 16,777,216 nodes. All output comparisons passed. Performance was mixed; row-major remained the stronger large-grid baseline. The result is recorded as exploratory, with no cache-miss claim because performance counters were unavailable.
