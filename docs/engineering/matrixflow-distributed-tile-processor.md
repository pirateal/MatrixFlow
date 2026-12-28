# MatrixFlow Distributed Tile Processor — First Validation

Date: 2026-12-28  
Branch: `matrixflow-cache-hunter-v1`

## Objective

Move beyond peer-to-peer payload exchange and test whether five independent runner processes can contribute distinct portions of one deterministic MatrixFlow computation.

## Workload

Compute the 20×20 matrix product:

`C = A × B (mod 16)`

The input matrices are generated deterministically by the test program. The output is calculated over the ring Z16. Five workers each calculate four distinct output rows (80 output elements per worker), producing complete coverage of all 400 output elements.

## Distributed workflow

1. Five independent GitHub-hosted runner jobs execute the worker program.
2. Each worker calculates only its assigned four-row tile.
3. Each worker publishes a JSON tile with row range, node identity and SHA-256 digest.
4. A dependent controller job downloads all five tile artifacts.
5. The controller checks worker coverage, tile shape and each digest.
6. The controller reconstructs the 20×20 result and independently recomputes the full matrix product on one process.
7. Every output element must match exactly; any missing, duplicate, corrupted or incorrect tile fails the workflow.

## Transport boundary

This initial distributed-compute proof uses GitHub Actions artifacts for worker-to-controller store-and-forward. It proves independent work partitioning, aggregation and deterministic correctness, but it does not yet demonstrate live TCP transfer of matrix operands or partial results. The existing MFC1/Pinggy mesh remains a separate live-TCP transport experiment.

## Success criteria

- Five of five worker tiles received.
- No duplicate or missing row ranges.
- All tile SHA-256 checks pass.
- All 400 reconstructed output elements match the single-process reference.
- A machine-readable report records worker tile digests and the final matrix digest.

## Next step after a passing run

Bridge this exact tile protocol to the existing MFC1 TCP fabric: send each worker's assigned input/operation metadata or partial-result tile over live TCP, return results to the controller, and preserve the same independent reference comparison. Then benchmark one, two and five workers using identical matrix sizes and report communication overhead separately from compute time.

## Interpretation

This is a small, exact arithmetic proof of distributed computation, not yet a performance claim. The use of Z16 keeps the first validation deterministic and aligned with MatrixFlow's four-bit symbol domain.
