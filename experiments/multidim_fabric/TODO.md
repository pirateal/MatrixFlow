# MatrixFlow multidimensional fabric — focused work list

Working branch: `mf-multidim-fabric-rtl-v1`

## Current sprint

- [x] Inspect the latest GitHub CPU run and identify the first failing stage.
- [x] Confirm comparator, ready/valid port, candidate gather, integrated lookup engine, and registered lookup pipeline all pass.
- [x] Diagnose the overflow assertion: the test queried untouched, uninitialized RAM buckets. Added explicit bucket clears; RAM arrays remain unreset to preserve memory inference.
- [x] Confirm the corrected memory test on GitHub CPU (run #51785863266 passed).
- [x] Extend bucket-memory tests for simultaneous writes to independent axes (run #51786043464 passed).
- [x] Confirm empty-bucket, simultaneous-write, invalid-slot, and clear/rewrite checks (run #51786167850 passed).
- [x] Refactor the directory into six independent packed-word memories (one synchronous read/write port per axis bank).
- [x] Run the Yosys generic memory inference/check step (run #51786043464 passed; this is not target-specific BRAM/ASIC signoff).
- [x] Connect registered bucket outputs to candidate gathering; add a frontend test for deduplication and overflow alignment.
- [x] Update the architecture document with memory organization, initialization requirements, bit budget, latency, throughput and back-pressure limitations.
- [x] Run the complete CPU workflow through benchmark/artifact upload (run #51786043464 passed). Latest complete workflow #51786167850 passed all RTL simulations, Yosys checks, Python tests, demo, benchmark and artifact upload.

## Design constraints

- Keep the experiment isolated on this branch; do not merge PR #25.
- Never treat a truncated bucket union or invalid record pointer as a valid miss/hit.
- Preserve deterministic lookup semantics and explicit ambiguity.
- Do not claim clockless hardware: this RTL prototype uses synchronous memories and clocked pipeline stages.
- Do not claim physical speed, power, or area from Icarus/Yosys generic statistics.

## Sprint note

This is a focused development queue, not a promise that work continues in the background after the conversation ends. Items are checked only after the relevant code and tests are completed.
