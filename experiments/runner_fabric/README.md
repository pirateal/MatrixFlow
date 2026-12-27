# Independent CPU Runner Fabric

A distributed-computation prototype using independent GitHub-hosted CPU runners. It demonstrates cross-runner data exchange and a communication-dependent reduction, not merely parallel CI jobs.

## Current computation: split-K INT4-style matrix-vector reduction

The deterministic workload is a 512 x 512 signed-integer matrix-vector product.

1. A coordinator publishes a work manifest through a GitHub Actions artifact.
2. Four independent worker jobs (Ubuntu 22.04 and 24.04) download it.
3. Each worker owns one quarter of the reduction axis (128 columns) and computes a partial sum for **all 512 output rows**.
4. Each worker uploads its partial-result shard as an artifact.
5. Four independent peer-receiver jobs each download all four shards, reduce the four partial sums for every output row, and compare the result with a serial reference.
6. A separate aggregator repeats the all-reduce and exact verification.

This is a real communication-dependent decomposition: no peer can produce the final vector without receiving the other workers' partial sums. The artifact service acts as a store-and-forward relay between ephemeral runners. This is not direct peer-to-peer TCP; hosted runners are not assumed to accept inbound connections.

## Validated results

### Four-worker row partition and all-to-all fan-out

Run [#52050504656](https://github.com/pirateal/MatrixFlow/actions/runs/52050504656) validated the first all-to-all topology: four compute workers, four peer receivers, and one aggregator. Every peer receiver downloaded and checked all four shards; all jobs passed.

### Four-worker split-K all-reduce

Run [#52050716387](https://github.com/pirateal/MatrixFlow/actions/runs/52050716387) validated the stronger reduction topology:

- Four workers computed disjoint 128-column slices for all 512 output rows.
- Each worker produced 512 partial sums and a shard checksum.
- Each of four peer-receiver jobs downloaded all four worker shards and independently reduced them.
- Every peer receiver reported `received_and_verified=4`.
- Each receiver and the final aggregator reported `rows_reduced=512 partial_terms=262144 exact_reference=PASS all_shards=PASS result=PASS`.

The final checksum matched the serial reference. This proves correct cross-runner partial-result exchange and all-reduce through the artifact relay. It does not yet demonstrate a wall-clock speedup.

## Next engineering gates

1. Measure worker compute time, artifact upload/download time, and end-to-end workflow latency separately.
2. Compare one, two, and four workers against a single-runner baseline.
3. Replace text shards with compact binary INT16/INT4 representations; validate exact reconstruction and count bytes transferred.
4. Add a ring or tree reduction and compare total messages and bytes.
5. Only then investigate live relay or overlay networking for lower-latency inter-node traffic.

Keep the tests deterministic and short. Correctness, transfer volume, and end-to-end latency must be reported separately.
