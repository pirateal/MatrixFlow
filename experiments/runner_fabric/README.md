# Independent CPU Runner Fabric

This is a small distributed-computation proof of concept using separate GitHub-hosted CPU runners.

## Communication model

1. A coordinator runner publishes a deterministic work manifest as an Actions artifact.
2. Four independent worker jobs (Ubuntu 22.04 and 24.04 allocations) download that manifest.
3. Each worker computes a disjoint quarter of a 512 x 512 signed-integer matrix-vector product.
4. Each worker publishes its result shard as a separate artifact.
5. A separate aggregator runner downloads all four shards, checks shard identity and coverage, verifies per-shard checksums, and recomputes every output row independently.

The artifact service is the store-and-forward message transport between ephemeral hosted runners. The jobs do not have direct peer-to-peer TCP connectivity in this design. This establishes real cross-runner data exchange and distributed work assignment without pretending that independent hosted runners share a private network.

## What a successful run proves

- Four distinct runner jobs consumed one coordinator-produced manifest.
- Each worker computed a disjoint row range.
- Result shards crossed job/runner boundaries through the artifact service.
- The aggregator reassembled all 512 output rows and checked them against a serial reference.
- The total workload was 512 x 512 = 262,144 multiply-accumulate terms.

## Next steps

1. Measure coordinator, worker, artifact transfer, and aggregation wall times separately.
2. Compare 1, 2, and 4 workers against a single-runner baseline.
3. Add a compact MatrixFlow INT4 payload and compare bytes transferred against an ordinary int32 result format.
4. Investigate a relay-based live transport only after the artifact-backed protocol is reliable. GitHub-hosted runners should not be assumed to accept inbound peer connections.

## First two hosted-runner validations

- Run [#52050167435](https://github.com/pirateal/MatrixFlow/actions/runs/52050167435): all coordinator, four worker, and aggregator jobs passed.
- Run [#52050170994](https://github.com/pirateal/MatrixFlow/actions/runs/52050170994): independently repeated the same four-worker exchange; all jobs passed.
- Each run reassembled 512/512 rows, checked all four shard checksums, and independently recomputed all 262,144 matrix elements. Both reported `exact_reference=PASS coverage=PASS result=PASS` with the same combined checksum.

This is a correctness proof of cross-runner store-and-forward communication. It is not yet a speedup claim: the current experiment does not time artifact upload/download separately or compare parallel wall time with a single-runner execution. It also does not establish direct socket connectivity between ephemeral GitHub runners.
