# Swarm Deck V3 — Experiment Catalogue

This catalogue describes what each public laboratory demonstrates, what it does not demonstrate, and the native experiment needed to turn an educational example into engineering evidence.

## 1. Boolean descriptor explorer

**Purpose:** show the complete finite set of two-input Boolean truth functions.

**Inputs:** a descriptor from 0 through 15 and Boolean values A and B.

**Output:** four outputs corresponding to 00, 01, 10 and 11 using the documented bit ordering.

**Correctness:** exhaustively evaluate all 16 descriptors across all four input combinations. Compare output to a direct reference expression.

**Limitations:** descriptor display does not prove a physical circuit layout or performance improvement.

**Native follow-up:** validate descriptor evaluation and composition in the MatrixFlow FP4 logic fabric; exhaustively test all possible primitive inputs and small composed circuits.

## 2. Full-adder truth table

**Purpose:** teach sum and carry-out behaviour.

**Inputs:** A, B and carry-in.

**Output:** sum bit and carry-out bit.

**Correctness:** the eight possible input combinations are exhaustively enumerated.

**Limitations:** this is a local educational truth table, not a worker-dispatched task.

**Native follow-up:** compare the composed MatrixFlow full-adder implementation against a reference implementation across all input combinations and multi-bit carry chains.

## 3. FP4 4×4 tile editor

**Purpose:** allow visitors to edit a 16-cell structure, rotate it, transpose it and inspect row sums.

**Inputs:** sixteen values in the range 0..15.

**Output:** updated visual layout, row sums modulo 16 and separate row carry counts.

**Correctness:** rotate and transpose should preserve the multiset of cell values; reset should restore the deterministic pattern; every cell remains in the four-bit domain.

**Limitations:** all operations are local JavaScript array transformations.

**Native follow-up:** compare equivalent native layouts and transformations, test losslessness, and measure data movement separately from arithmetic.

## 4. FP4 vector arithmetic

**Purpose:** demonstrate four-bit wrapping addition with separately counted carries.

**Inputs:** equal-length vectors with integer values from 0 through 15.

**Output:** per-cell modulo-16 sums and carry count.

**Correctness:** compare each cell to (a[i] + b[i]) & 15 and count overflow cases independently.

**Limitations:** does not prove the distributed worker pool executed the operation.

**Native follow-up:** run the same fixed vectors through the worker capability and compare the returned result and checksum against the local reference.

## 5. Browser cache-layout benchmark

**Purpose:** compare a simple matrix multiplication loop order with a blocked loop order on the visitor's browser JavaScript runtime.

**Inputs:** deterministic Float64 matrices, dimension 32/64/96/128 and tile size 4/8/16/32.

**Output:** elapsed browser time, checksums and maximum element-wise difference.

**Correctness:** both kernels must produce numerically equivalent output within a defined floating-point tolerance.

**Limitations:** browser JIT compilation, garbage collection, device power state, CPU frequency scaling, other browser tabs and machine load influence results. The benchmark does not read hardware cache counters or prove an L1/L2/L3 hit-rate change.

**Native follow-up:** run native C/C++ or project-runtime kernels; record CPU model, cache topology, compiler and flags, thread count, warm-up, repetitions, raw samples and checksums. Sweep tile size and include a conventional baseline.

## 6. Distributed worker-failure simulator

**Purpose:** explain task leases, worker loss, requeue, standby promotion and recovery.

**Inputs:** simulated worker roster and a scripted failure action.

**Output:** local task states and a local event timeline.

**Correctness:** verify that the failed worker becomes offline, its leased tasks return to the queue, one standby is promoted and a recovered worker returns as standby.

**Limitations:** simulation state is not connected to the live controller and is not a failover test.

**Native follow-up:** after the authenticated pool is fully registered, inject a controlled worker disconnect, verify the controller's promotion event and prove that affected work is safely re-leased and completes with matching checksums.

## 7. AI agent hand-off walkthrough

**Purpose:** show a Planner → Engineer → Verifier responsibility split.

**Inputs:** a sample compute request.

**Output:** scripted example of task decomposition, implementation and verification.

**Limitations:** the walkthrough is not evidence of live multi-agent execution.

**Native follow-up:** invoke actual permission-scoped models, persist message provenance, require structured task output, run deterministic checks and record model identity, hardware, token usage and tool outcomes.

## 8. Code Lab

**Purpose:** allow local command queries over the public snapshot and safe browser-only JavaScript experiments.

**Commands:** help, status, nodes, events, about, FP4 add, XOR and clear.

**Limitations:** no Linux shell, worker filesystem, private RPC or remote task dispatch. The JavaScript iframe is disposable and has no network access.

**Future follow-up:** expand the local visualisation language or add signed downloadable examples; do not expose a general-purpose remote shell.

## Result publication requirements

When a native MatrixFlow experiment is ready to publish, include source path and immutable commit SHA, workflow run URL or exact reproduction command, runner OS and architecture, CPU model and cache inventory where available, input dimensions and encoding, compiler/runtime versions and flags, baseline and comparison method, correctness check and checksum, timing method and repetitions, raw samples, and known limitations.

Only validated native results should be promoted into public benchmark history. Browser demonstrations must retain their local/synthetic label.
