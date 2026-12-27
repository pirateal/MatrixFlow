# MatrixFlow Conway — Four-Worker Live Halo Exchange

**Implementation status:** committed; the live four-worker workflow is configured to run on this branch. Results are pending until GitHub Actions completes.  
**Compute topology:** four independent GitHub-hosted worker jobs arranged as a 2 × 2 grid.  
**Transport:** existing MatrixFlow MFC1 authenticated outbound HTTPS relay, hosted temporarily by a fifth gateway job.

## 1. What is now implemented

The new worker program is:

\`experiments/conway_life/conway_distributed_worker.py\`

The workflow is:

\`.github/workflows/matrixflow-conway-four-worker-live.yml\`

It reuses the MFC1 code already developed and exercised by MatrixFlow's cross-runner work:

- \`experiments/network_controller/agent.py\`
- \`experiments/network_controller/controller.py\`
- \`experiments/network_controller/auth.py\`
- \`experiments/network_controller/protocol.py\`
- \`experiments/network_controller/durable_task_queue.py\`

Each worker receives a distinct GitHub Actions OIDC audience (\`mfc-user-a\` through \`mfc-user-d\`). The relay verifies the token and restricts each identity to the other three configured worker identities.

The temporary controller binds to loopback on the gateway runner. A temporary Cloudflare HTTPS tunnel exposes the controller to the workers. The tunnel URL is published to a temporary GitHub issue; OIDC credentials are never placed in the issue. The cleanup job closes the rendezvous issue and removes its comments.

## 2. Distributed world and ownership

The initial world is 128 × 128 cells, divided into four 64 × 64 tiles:

| Worker | Grid position | Global tile origin |
|---|---|---|
| A | top-left | (0, 0) |
| B | top-right | (64, 0) |
| C | bottom-left | (0, 64) |
| D | bottom-right | (64, 64) |

Every worker owns and updates only its local 64 × 64 tile. It does not receive the full board from the other workers.

## 3. Halo exchange protocol

For each generation, each worker:

1. Builds a one-cell perimeter from its owned tile (top, bottom, left, right and corners).
2. Sends that perimeter to each of the other three worker identities using MFC1 binary messages.
3. Receives one generation-tagged perimeter from each peer.
4. Validates the sender, scenario, generation, board geometry, cell values and expected perimeter size.
5. Reconstructs the remote one-cell halo needed around its owned tile.
6. Calculates only its own next-generation 64 × 64 interior.
7. Compares the resulting tile against the corresponding slice of an independently evolved scalar reference world.

The protocol sends only edge/corner state, not the complete 128 × 128 board. For a 64 × 64 tile the perimeter contains 252 unique cells. The current first implementation broadcasts that perimeter to all three peers, even though a recipient only consumes the boundary coordinates needed for its halo. This deliberately favours a simple, auditable implementation over minimum message bytes; a later version can send only each recipient's required edge and corner strips.

There are 12 directed worker-to-worker messages per generation (four senders × three recipients). With four live scenarios and 12 generations per scenario, the expected workload is 48 global generations, 144 outgoing messages per worker and 576 directed messages in total.

## 4. Scenarios

The live workflow tests:

- A glider crossing the vertical tile seam.
- A glider crossing the horizontal tile seam.
- A glider crossing the four-worker corner.
- A deterministic sparse random world.

All four workers run the same scenario sequence and generation count. Every local generation is compared exactly with the relevant region of the scalar full-world reference. The reference computation is a correctness oracle, not part of the distributed data path.

## 5. Local simulator before network execution

Before allocating the four worker jobs, \`--self-test\` performs a local 2 × 2 halo-exchange simulation. It verifies six patterns over 24 generations each:

- Vertical-seam glider.
- Horizontal-seam glider.
- Four-way-corner glider.
- Sparse seeded world.
- Dense seeded world.
- Stable block plus period-two blinker.

It also rejects a wrong sender identity and a stale generation number.

Reproduce on Linux or macOS with Python 3.12:

\`\`\`bash
PYTHONPATH=experiments/network_controller \\
  python experiments/conway_life/conway_distributed_worker.py --self-test
\`\`\`

## 6. Run and result acceptance

The workflow push trigger targets \`matrixflow-cache-hunter-v1\` and the Conway worker/MFC1 source paths. It executes:

1. Local four-way halo self-test.
2. Temporary MFC1 controller and secure OIDC identity configuration.
3. Four independent CPU worker jobs.
4. Per-generation halo message exchange and exact scalar comparison.
5. Per-worker logs and gateway diagnostics as workflow artifacts.
6. Temporary rendezvous cleanup.

Acceptance requires all four worker jobs to print \`CONWAY_DISTRIBUTED_WORKER_PASS\`, the gateway to print \`CONWAY_FOUR_WORKER_GATEWAY_PASS\`, all per-scenario exactness checks to pass, and the cleanup job to succeed.

The worker reports include messages and payload bytes sent/received, send time, receive/wait time, local compute time, reference time, local tile SHA-256 and reference full-world SHA-256.

## 7. Important transport distinction

This is live, generation-by-generation application messaging, unlike GitHub Actions artifact store-and-forward. It is still a **hub-and-spoke relay**: all workers initiate outbound HTTPS to a temporary controller. It is not direct runner-to-runner TCP, RDMA/RoCE, coherent shared memory or one pooled cache.

The test therefore answers: can four independently scheduled CPU workers compute separate Conway tiles and exchange exact halo state through MatrixFlow's authenticated relay without changing the result?

It does not yet answer how fast a persistent QUIC/TCP data plane or direct transport would be. MFC1 polling and per-message HTTP overhead may dominate this small prototype. Network exchange, synchronization wait, local computation and scalar-reference time are reported separately so those costs are not conflated.

## 8. Next optimization steps after a successful run

1. Replace broadcast of all three peer perimeters with only the specific edge/corner values required by each recipient.
2. Pack binary halo cells to bits rather than JSON integer triplets.
3. Add a persistent-stream transport option and compare it against MFC1 polling with the same seeds and payloads.
4. Benchmark temporal blocking with wider halos (2, 4 and 8 cells) and several local generations per exchange.
5. Scale the same protocol from four to 20 workers in a larger 2D process grid only after the four-worker tests are proven.

## 9. First GitHub Actions execution

Workflow run: [#52116105207](https://github.com/pirateal/MatrixFlow/actions/runs/52116105207).

- The local four-way halo self-test completed successfully.
- It passed all six scenarios for 24 generations each (144 global reference generations).
- It verified 252 boundary cells per tile perimeter and rejected invalid sender/generation examples.
- The rendezvous/bootstrap job completed successfully.
- At the last recorded status, the gateway and all four worker jobs were queued. No live cross-runner halo transfer or distributed performance result is claimed yet.



## 10. Current live workflow status

[Four-worker workflow run #52116105207](https://github.com/pirateal/MatrixFlow/actions/runs/52116105207):

- Local four-worker halo verification: **PASS**.
- Temporary rendezvous/bootstrap: **PASS**.
- Gateway and the four live worker jobs: queued at the latest check.
- No separate-host halo exchange, four-worker speedup, or network throughput result is claimed yet.

The branch's single-CPU validation [#52115528721](https://github.com/pirateal/MatrixFlow/actions/runs/52115528721) also completed successfully, including compilation and correctness checks for both Conway C++ programs. Its short thread microbenchmark showed the 1-thread path faster than 2/4 threads; that result is recorded as inconclusive because the quick workload is too short and worker threads are recreated each generation.

