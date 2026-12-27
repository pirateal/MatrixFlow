# MatrixFlow Petals distributed CPU inference: verified baseline

## Purpose

This experiment validates distributed transformer inference across independent GitHub-hosted CPU runners using Petals/Hivemind discovery and relay transport. It is a reproducible reference implementation for MatrixFlow's multi-host compute fabric; it is not yet a MatrixFlow-native inference engine.

## Verified four-peer result

- Workflow: [MatrixFlow Petals Four-Peer BLOOM-560M Baseline](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-petals-four-peer.yml)
- Successful run: [GitHub Actions #52086577114](https://github.com/pirateal/MatrixFlow/actions/runs/52086577114)
- Model: `bigscience/bloom-560m` (24 transformer blocks)
- Runtime: Python 3.10, CPU-only PyTorch 2.1.2, Petals 2.2.0.post1, Hivemind 1.1.10.post2, NumPy 1.26.4
- Four separate Ubuntu runners, each reporting a non-zero inbound relay circuit count (six in the captured run).
- Block ownership and load:
  - peer-0: blocks 0–5
  - peer-1: blocks 6–11
  - peer-2: blocks 12–17
  - peer-3: blocks 18–23
- Client discovered exactly four online workers and complete coverage: `REMOTE_BLOCK_COVERAGE=24/24`, `REMOTE_WORKER_COUNT=4`.
- Distributed forward pass passed; output shape `(1, 1, 1024)`, finite values.
- Eight greedy decode steps passed and produced: `The first step is to determine the number of`.
- All five GitHub Actions jobs (four peers + generation client) completed successfully.

### Measurements from run #52086577114

| Measurement | Result |
|---|---:|
| Direct distributed forward RPC | 1.993358 s |
| Eight-token generation interval | 7.172614 s |
| Generation rate over that interval | approximately 1.12 tokens/s |
| Remote workers | 4 |
| Remote model blocks | 24/24 |

The generation interval includes the measured session's work and should not be treated as a steady-state decode benchmark. The single synthetic forward RPC is not a full throughput benchmark either. These measurements establish a baseline for subsequent controlled comparisons, not proof that four peers are faster than two.

## Earlier two-peer reference

The two-peer BLOOM-560M experiment previously passed in [run #52073339769](https://github.com/pirateal/MatrixFlow/actions/runs/52073339769). It covered 24/24 blocks across two peers, completed direct tensor RPC, distributed forward, and eight-token generation. The reported generation interval was about 4.261 seconds (approximately 1.88 tokens/s for that short run). The two-peer and four-peer measurements are not yet a controlled apples-to-apples comparison: runner load, network conditions, startup, and measurement details can vary.

## How to reproduce

1. Open the workflow linked above.
2. Select **Run workflow** on the `matrixflow-four-peer-petals-mainline` branch, or push a change to one of the workflow's watched files on that branch.
3. Wait for all five jobs to complete.
4. Confirm the client log contains:
   - `REMOTE_BLOCK_COVERAGE=24/24`
   - `REMOTE_WORKER_COUNT=4`
   - `DISTRIBUTED_PETALS_FORWARD=PASS`
   - `TOKEN_GENERATION=PASS`
   - `PETALS_FOUR_PEER_INFERENCE=PASS`
5. Confirm each peer log reports `PETALS_RELAY_TRANSPORT=PASS` and `PETALS_PEER_BLOCK_LOAD=PASS`.

The workflow uploads peer logs and the inference metrics/client log as GitHub Actions artifacts. The successful run's inference artifact is [available here](https://github.com/pirateal/MatrixFlow/actions/runs/52086577114/artifacts/17966813157).

## What this proves—and what it does not

**Proven:** four independent hosted CPU workers were discoverable over the Petals/Hivemind DHT, relay transport was active on each worker, all model blocks were remotely available, the client executed a distributed transformer forward, and autoregressive token generation completed.

**Not proven:** higher throughput than a single host or two peers; scaling efficiency; sustained multi-minute throughput; model-quality parity against a local reference; resilience to worker loss; RDMA/RoCE; MatrixFlow-native tensor scheduling; or large-model capacity beyond this BLOOM-560M test.

## Next engineering steps

1. Repeat the same test several times and collect median/p95 startup, RPC, and per-token decode latency.
2. Run controlled 1-, 2-, and 4-peer comparisons with identical model, prompt, token count, and runner class.
3. Test a larger model only after the baseline remains repeatable; record memory use and block placement.
4. Add worker-loss and rejoin tests.
5. Use these measured transport and scheduling results as a reference when implementing the MatrixFlow Hardware Resource Fabric. Keep advertised runner capability separate from measured capability and verified connectivity.

## Mainline reproduction confirmation

The focused change was recreated from current `main` in [PR #522](https://github.com/pirateal/MatrixFlow/pull/522), without importing the experimental branch's unrelated history. The clean mainline copy passed in [Actions run #52086956293](https://github.com/pirateal/MatrixFlow/actions/runs/52086956293).

- All five jobs completed successfully: four peer workers and the generation client.
- Four workers were discovered and all 24 model blocks were available.
- Distributed forward passed; eight-token generation passed.
- Mainline-copy direct forward RPC: 2.422881 s.
- Mainline-copy eight-token generation interval: 8.047667 s (approximately 0.99 tokens/s).
- Generated text again began: `The first step is to determine the number of`.

This confirms the focused implementation reproduces successfully from current mainline. It does not establish that four peers outperform two peers; the two recorded runs are short measurements under different runner/network conditions.
