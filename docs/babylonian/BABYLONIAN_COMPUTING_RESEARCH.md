# MatrixFlow Babylonian Computing Research

**Project:** S60 — Babylonian Sexagesimal Computing  
**Branch:** `matrixflow-babylonian-s60-v1`  
**Status:** Initial reference engine and first hosted-test design  
**Scope:** CPU-first; Ubuntu x86-64 and ARM64; no changes to `main`.

## Research question

Can a computational fabric use Babylonian sexagesimal mathematics as its primary
numeric representation while executing on modern CPU hardware? Which workloads,
data layouts, and cache strategies are useful compared with conventional integer
representations?

This is an empirical question. No claim is made that base 60 is faster, smaller,
or universally superior to binary arithmetic.

## Historical constraints

Old Babylonian mathematics used a positional base-60 number system. In the
historical notation, a zero placeholder and a fixed radix point were not used
consistently; magnitude and fractional placement could depend on context. A
modern simulator therefore needs explicit metadata for sign, scale, and zero,
but these are engineering conveniences rather than faithful reproductions of
the original written notation.

Division was commonly performed by multiplying by a reciprocal. Reciprocal
tables were especially useful for regular numbers, whose reduced denominators
have only factors 2, 3, and 5 and therefore have terminating base-60 expansions.
Other reciprocals require approximation or another procedure.

Plimpton 322 is a major Old Babylonian mathematical tablet containing
sexagesimal numerical columns associated with sophisticated geometric
calculations. Its interpretation remains a subject of scholarship; this project
does not assume a single disputed interpretation.

## Architecture

The initial reference implementation lives in
`experiments/babylonian_s60/`.

- S60 digit domain: 0 through 59.
- Positional integer arithmetic: exact base-60 carry and borrow.
- Fixed-point representation: signed integer coefficient divided by 60^scale.
- Reciprocal engine: exact terminating reciprocal detection and explicit
  precision-limited division.
- FP4 mapping: two 4-bit elements encode one S60 digit; 60 valid encodings out
  of 256 possible pairs.
- Matrix operations: exact arithmetic over S60 values.
- Native benchmark: four-digit S60 carry arithmetic versus packed uint32
  arithmetic across multiple working-set sizes.

This implements sexagesimal mathematics on binary computers. It does not
remove binary representation from the underlying CPU.

## Experimental protocol

1. Correctness precedes performance.
2. Use identical input values and logical outputs for competing encodings.
3. Record architecture, CPU model, cache sizes, compiler and compiler flags.
4. Test x86-64 and ARM64 separately.
5. Preserve raw JSON artifacts and source commit identifiers.
6. Report repeated measurements; do not infer physical cache residency solely
   from nominal working-set size.
7. Distinguish arithmetic cost from encoding/decoding and memory-layout cost.
8. No CUDA dependency in the first phase.

## Initial hypotheses (not results)

- Base-60 digit arithmetic has a more complex carry path than native binary
  integer addition on conventional CPUs.
- Precomputed reciprocal and multiplication tables may trade memory traffic
  for arithmetic, depending on cache residency and access patterns.
- An S60 digit stored as two FP4 nibbles uses one byte per digit in this initial
  implementation; it is not automatically denser than a packed integer.
- Cache blocking and structure-of-arrays layouts may affect throughput more
  than radix choice for some workloads.

## Historical and mathematical references

- MacTutor, *Babylonian Mathematics*:
  https://mathshistory.st-andrews.ac.uk/HistTopics/Babylonian_mathematics/
- Tufts, *A History of Mathematics — Ancient Arithmetic*:
  https://sites.tufts.edu/ancientarithmetic/
- Friberg, *Methods and traditions of Babylonian mathematics*:
  https://doi.org/10.1016/0315-0860(81)90069-0
- Mansfield, *Plimpton 322: A Study of Rectangles* (2021):
  https://link.springer.com/article/10.1007/s10699-021-09806-0
- *Plimpton 322: A Universal Cuneiform Table*:
  https://www.sav.sk/journals/uploads/0301131701H390_O.pdf

## Current evidence status

No benchmark result is claimed in this charter. The implementation and
cross-architecture workflow must pass before any performance conclusion is
recorded.
