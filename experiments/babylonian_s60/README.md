# MatrixFlow Babylonian S60 Computing

This experiment studies Old Babylonian sexagesimal (base-60) arithmetic as an
alternative mathematical representation for computational structures.

It does not claim that the Babylonians had electronic computers, binary logic,
or modern floating-point notation. It separates historically informed notation
from explicit modern implementation choices.

## First implementation

- `s60.py`: exact integer and fixed-point S60 arithmetic, reciprocal
  termination, FP4-nibble digit mapping, and exact matrix multiplication.
- `test_s60.py`: exhaustive one-digit arithmetic tests, deterministic
  multi-digit tests, reciprocal tests, and matrix tests.
- `bench_s60.c`: native C11 cache-working-set comparison of four-digit S60
  carry arithmetic against packed `uint32_t` arithmetic.

An S60 digit is in [0,59]. The FP4 mapping stores it as two nibbles:
high = digit >> 4, low = digit & 15. Only 60 of 256 nibble pairs are valid.
This is an encoding experiment, not a historical Babylonian representation.

## Run locally

```sh
python -m unittest discover -s experiments/babylonian_s60 -v
cc -O3 -std=c11 -Wall -Wextra -Werror experiments/babylonian_s60/bench_s60.c -o /tmp/bench_s60
/tmp/bench_s60
```

The native benchmark reports timings and exact-output validation. Its first
version is a narrow arithmetic microbenchmark, not evidence that S60 is faster
overall. Working sets are 4 KiB, 32 KiB, 256 KiB, 2 MiB and 16 MiB. Record
runner cache topology alongside every result.

## Next gates

1. Validate x86-64 and ARM64 arithmetic correctness.
2. Add cache-blocked and structure-of-arrays layouts.
3. Compare S60 scalar, packed FP4-pair, and conventional integer encodings.
4. Add S60 matrix and multidimensional workloads.
5. Only then evaluate distributed execution across MatrixFlow workers.


## Alternative representations and carry-table experiment

The second phase adds:

- `layouts.py`: a 7,200-state precomputed S60 addition/carry table and a
  big-endian six-bit packed digit format. Six-bit codes 60..63 are reserved and
  rejected; byte padding is checked.
- `test_layouts.py`: exhaustive carry-table-state validation, randomized
  widths up to 128 digits, packed-six round trips over many lengths, and
  malformed-input rejection.
- `bench_carry_tables.c`: native C11 comparison of division/remainder carry
  arithmetic against table-driven carry arithmetic for eight-digit numbers.
  It validates every output before timing and emits JSON Lines records.
- The hosted x86-64/ARM64 workflow compiles and runs the new benchmark and
  archives its output with the existing results.

The table is small (60 x 60 x 2 entries) and should be cache-friendly, but
random table accesses may still cost more than arithmetic. The benchmark tests
this rather than assuming a lookup table wins. Six-bit packing reduces storage
from eight bits to six bits per digit in theory, but requires bit extraction;
the next benchmark must measure both storage footprint and encode/decode cost.

## Current comparison matrix

| Representation / strategy | Digit storage | Main hypothesis | Main risk |
|---|---:|---|---|
| Byte-per-digit S60 | 8 bits | Simple and fast digit access | 25% storage overhead vs 6-bit ideal |
| FP4 pair | 8 bits | Direct integration with MatrixFlow FP4 fabric | Two nibbles per digit, not compact |
| Packed six-bit | 6 bits | 25% less storage than byte digits | Cross-byte extraction and alignment |
| Carry lookup table | 8 bits per input digit | Avoid division/remainder in carry path | Lookup latency/cache effects |
| Native uint32 | 32 bits per four-digit word | Hardware-native arithmetic baseline | Different range and conversion boundary |

No representation is declared the winner until the same workload, input values,
output semantics, correctness checks, and repeated measurements are compared.


## Packed-six arithmetic benchmark

`bench_packed6.c` compares full eight-digit S60 addition with carry propagation
using byte-per-digit storage and packed six-bit storage. It validates decoded
outputs byte-for-byte before timing. It reports operand storage, median
nanoseconds per eight-digit item, and the packed-versus-byte speedup.

This is deliberately an end-to-end packed-kernel measurement: the packed
implementation must extract six-bit digits and write the packed result. The
benchmark does not hide those costs behind a pre-unpacked array. The workflow
runs it on x86-64 and ARM64 and preserves JSON Lines output.

The benchmark complements the storage round-trip tests; storage savings alone
do not establish a throughput improvement.


## FP4 bit-sliced bridge and MCCE adapter

- `fp4_bridge.py` maps 64 S60 digits into six Boolean bit planes and implements parallel base-60 addition/carry.
- `test_fp4_bridge.py` exhaustively checks all 7,200 digit-pair/carry states and randomized independent-lane batches.
- `bench_fp4_bridge.c` measures the bridge against byte-digit scalar arithmetic, including transpose costs.
- `s60_mcce_adapter.c` reuses the existing MCCE cache discovery, L1/L2/L3 tile planner and 4D lattice mapping. It compares flat scalar, nested MCCE scalar, nested six-plane and 4D lattice six-plane execution.

Hosted Phase 4 results and interpretation: `docs/babylonian/S60_PHASE4_FP4_MCCE_RESULTS.md`.

The six-plane circuit is currently a correctness bridge, not a performance default. MCCE scalar tiling showed an architecture-dependent result: useful on the tested ARM64 allocation, approximately neutral on the tested x86-64 allocation. Repeatability testing remains required.


## Native six-plane storage

The MCCE adapter now also benchmarks a persistent native bit-plane layout. It stores A, B and sum as six planes each, plus one carry-in and one carry-out plane. A 64-bit word therefore processes 64 S60 digits without per-tile transposition. The complete input/output working set uses 20 bits per digit (2.5 bytes), half the byte-array reference's 40 bits per digit.

The native plane benchmark is compute-only once data is in that layout. Its verification regenerates the scalar inputs, checks every output digit and carry, and requires exact logical-order hashes. End-to-end conversion and multi-operation reuse remain separate follow-up measurements.

Phase 5 hosted measurements: `docs/babylonian/S60_PHASE5_NATIVE_PLANES_RESULTS.md`. In the first fresh allocation, native planes were 6.05–7.12x faster than byte scalar on ARM64, while x86-64 ranged from approximately tied to 10% faster. Repeat allocations and chained-operation tests are required before making this the default.


## End-to-end chained pipeline

`bench_pipeline.c` measures byte input conversion, multiple dependent S60 additions while values remain in six-plane storage, and final byte output conversion. It compares 2, 4, 8, 16 and 32 chained stages across the five working-set sizes, with exact intermediate and final correctness checks.

Phase 6 results: `docs/babylonian/S60_PHASE6_PIPELINE_RESULTS.md`. On the tested ARM64 allocation, the end-to-end native path only narrowly crossed break-even at 32 stages (about 1.02–1.04x). On x86-64 it remained slower at every tested stage count. This is why native planes remain an optional ARM-oriented research path rather than a default representation.


Long-chain extension (64 and 128 dependent stages): `docs/babylonian/S60_PHASE7_LONG_CHAIN_RESULTS.md`. On the tested ARM64 runner, end-to-end native planes reached 1.34–1.63x versus byte scalar at 64–128 stages in the corrected successful run. The same representation remained slower on x86-64. Treat this as an ARM64 workload-specific path; CI is validating the 35-record extended matrix.


## Architecture-specific research tracks

The next phase separates optimization priorities without splitting the arithmetic semantics: x86-64 investigates cache-capacity-relative blocking and fused tiles; ARM64 investigates persistent six-plane chains and their break-even point; heterogeneous execution is deferred until both local paths are qualified. See `docs/babylonian/S60_ARCHITECTURE_SPLIT_RESEARCH_PLAN.md` for hypotheses, success criteria and benchmark discipline.


## Independent x86-64 and ARM64 research tracks

The hosted workflow now includes separate architecture-focused jobs in addition to the shared correctness and baseline matrix:

- `bench_x86_cache_tiles.c`: compares conventional binary digit arithmetic using full-array stage passes against cache-tiled stage execution. It sweeps four working-set sizes, three tile sizes and three chain lengths, validating both paths against the same independent reference.
- `bench_pipeline.c` compiled with `S60_ARM_LONG_CHAIN`: runs end-to-end six-plane S60 chains at 128, 256 and 512 stages on smaller cache-resident working sets. Input and output conversion costs are included.

Both jobs record CPU/cache topology and upload raw NDJSON plus runner metadata. Their results are architecture-specific; neither track changes the shared arithmetic contract or declares a default representation. Workflow: `.github/workflows/matrixflow-babylonian-s60.yml`.
 
## Architecture-aware execution policy

`s60_dispatch.h` defines a conservative workload planner shared by x86-64 and ARM64. It uses architecture, working-set size, chain length and detected cache capacities to select a candidate kernel class:

- ARM64 persistent six-plane chain only for at least 128 dependent stages when the per-array working set fits the detected L2.
- x86-64 cache-tiled binary candidate for short chains when the working set falls between detected L2 and L3.
- Portable flat binary fallback for unknown architectures and workloads outside those measured regions.

The policy is deliberately conservative and is not yet a universal runtime executor: it returns a candidate plan, and the caller must verify the selected kernel is available. Its boundary tests run on both hosted architectures in the shared workflow. See `test_dispatch.c`.
 
## Reusable architecture-selected execution engine

The experimental C engine is now exposed through `s60_engine.h` / `s60_engine.c`:

- `s60_engine_create(max_digits)` allocates reusable byte scratch and persistent six-plane scratch once.
- `s60_engine_execute(...)` applies the shared workload planner and invokes the selected flat-binary, cache-tiled binary, or persistent six-plane chain kernel.
- `s60_engine_destroy(...)` releases the reusable workspace.
- The return value identifies the kernel actually executed. ARM64 plane selection falls back to flat binary when the active digit count is not a multiple of 64.
- Each call requires the workload's `working_set_bytes` to equal the active digit count. Input digit arrays must contain values 0..59 and carry-in values 0..1.

The current kernels preserve the S60 stage contract: first stage is `a+b+carry_in`; subsequent stages are `previous_sum+c+previous_carry`. Every stage emits a normalized digit 0..59 and carry 0..1. The engine is a reusable C research API, not yet wired into a general MatrixFlow runtime service.

`test_engine.c` validates selected-kernel identity and exact outputs for flat, tiled, and plane execution, includes an irregular-length fallback, and exhaustively tests all 60×60 digit pairs with both carry-in values through the plane kernel. The hosted workflow compiles and runs these tests on x86-64 and ARM64.
Phase 10 execution-engine implementation and qualification methodology: [S60_PHASE10_EXECUTION_ENGINE.md](../../docs/babylonian/S60_PHASE10_EXECUTION_ENGINE.md).
