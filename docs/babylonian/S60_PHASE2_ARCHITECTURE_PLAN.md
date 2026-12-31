# S60 Phase 2 — Representation and MatrixFlow Integration Plan

**Date:** 2026-12-31  
**Branch:** `matrixflow-babylonian-s60-v1`  
**Status:** implementation added; hosted comparison running

## Objective

Explore whether Babylonian sexagesimal mathematics can be represented and
executed efficiently by combining several existing MatrixFlow capabilities.
Do not assume that the historical radix itself creates a speed advantage.
Measure the complete cost of representation, conversion, arithmetic, memory
traffic, cache blocking and result validation.

## Architectural combinations to test

### 1. Mathematical model layer

Keep the S60 semantics explicit:
- digits 0..59;
- positional integer values;
- signed fixed-point values with explicit scale metadata;
- exact operations where possible;
- explicit truncation/rounding policy for non-terminating division;
- reciprocal classification based on reduced denominator factors 2, 3 and 5.

This layer is the correctness oracle. Optimized kernels must match it exactly.

### 2. Representation layer

Compare independent layouts rather than mixing them into one result:

| Layout | Encoding | Expected trade-off |
|---|---|---|
| Byte digit | one byte per digit | simplest indexing and carry handling |
| FP4 pair | two 4-bit nibbles per digit | directly addressable by MatrixFlow FP4 fabric; 8 bits total |
| Packed six-bit | 6 bits per digit | minimum fixed-width storage for 60 values; bit extraction cost |
| Packed word | multiple digits in 32/64-bit words | native arithmetic opportunities; conversion and correction cost |

Do not equate FP4 pair storage with IEEE floating-point FP4. Here FP4 means
four-bit MatrixFlow elements / logic lanes.

### 3. Arithmetic execution layer

Test several implementations of the same mathematical operation:

- direct S60 carry using quotient/remainder;
- precomputed digit-pair carry table;
- packed-word binary addition plus base-60 correction;
- FP4 truth-table / bit-sliced carry network;
- reciprocal lookup for regular divisors;
- exact scalar reference for every optimized implementation.

The lookup table is only 7,200 carry states. It may fit comfortably in cache, but
its dependent loads may still lose to arithmetic. The current hosted test is
designed to establish whether it wins.

### 4. MatrixFlow cache-compute integration

Reuse, do not replace, the existing MCCE architecture in
`experiments/cache_compute/`:

- reuse cache topology discovery and tile budgeting;
- reuse its flat, blocked, fused and multidimensional traversal strategies;
- retain the existing FP4 backend selection and scalar validation patterns;
- add S60 kernels as a new workload, not a second cache manager;
- compare byte, FP4-pair and packed-six-bit arrays under the same tile sizes;
- measure both compute-only time and end-to-end time including packing/unpacking.

The first integration should be a standalone S60 MCCE adapter or companion
benchmark. Do not modify the established MCCE baseline until the S60 adapter
has matching outputs and independent test coverage.

### 5. Fabric and circuit integration

MatrixFlow already has FP4 LUT logic and bit-sliced ALU experiments. A promising
prototype is to encode a 0..59 digit as six binary planes (or two FP4 nibbles),
perform six-bit addition through a bit-sliced network, and apply the modulo-60
correction while propagating carry to the next digit.

Compare:
1. software byte-digit kernel;
2. table-driven byte-digit kernel;
3. bit-sliced six-plane logic;
4. two-nibble FP4 logic implementation.

Count logical gates / LUT operations as well as CPU wall time. A circuit-shaped
implementation is not automatically a faster CPU implementation; it may be
valuable for reusable programmable structure or parallel lane execution.

### 6. Distributed execution

Only after local kernels are correct and competitive:
- partition independent S60 matrix tiles across existing authenticated workers;
- reuse MatrixFlow networking, worker registration and task/result protocols;
- keep numeric format and scale metadata in task descriptors;
- verify deterministic exact results at the coordinator;
- measure serialization and network overhead separately from compute.

Do not create a new networking layer for this experiment.

## Current phase 2 implementation

- `layouts.py`: exact six-bit pack/unpack and precomputed carry table.
- `test_layouts.py`: exhaustive table-state checks and randomized packing/
  addition tests.
- `bench_carry_tables.c`: native carry-table versus quotient/remainder
  benchmark, with correctness verification before timing.
- Workflow extended to execute these tests on Ubuntu x86-64 and ARM64 and
  preserve JSON/JSONL output artifacts.

## Benchmark discipline

For every comparison:
- same logical input and output;
- correctness before timing;
- warm-up and repeated timed samples;
- report median and spread, not only best time;
- record CPU architecture, model, cache topology and compiler;
- report bytes moved and working-set size;
- distinguish throughput from latency;
- include packing/unpacking in an end-to-end measurement;
- retain raw result artifacts and commit SHA;
- never call a working-set size proof of cache residency.

## Decision gates

A representation advances only if it has:
1. exact correctness;
2. a measured benefit on at least one meaningful workload;
3. no unexplained regression on the other architecture;
4. documented memory and conversion costs;
5. a reproducible test and runner artifact.

The research may legitimately conclude that S60 is useful for some mathematical
workloads but not as a general-purpose CPU radix. That is still a valuable result.
