# MatrixFlow Petals four-runner model selection

## Decision: test TinyLlama 1.1B as the next four-worker candidate

The four-worker Petals model sweep on 2026-12-28 was not a valid comparison for BLOOM-1B1 or TinyLlama. Its workflow launched three model clients and twelve workers concurrently. The clients occupied runner slots while waiting for their routes. Artifact inspection showed only the first worker for a model had actually loaded its assigned blocks before the client timed out; later peer jobs exited when the client job had already failed. Therefore, those failures do not establish that BLOOM-1B1 or TinyLlama cannot run under Petals.

A dedicated single-model workflow now isolates TinyLlama 1.1B across exactly four workers:
- Workflow: `.github/workflows/matrixflow-petals-four-worker-tinyllama.yml`
- Commit: `607a94bfc1c884055e8e52bac1441130605e249e`
- Run: [52737881307](https://github.com/pirateal/MatrixFlow/actions/runs/52737881307)
- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Petals partition: 22 transformer blocks, split 6 / 6 / 5 / 5 across four independent Ubuntu CPU workers.
- Client requests 16 generated tokens.
- The benchmark verifies all 22 blocks, four distinct worker peers, and that every worker processes each generated decode step.
- Transport remains Hivemind DHT + MatrixFlow static relay.

At ledger creation time, the run was queued/in progress because the separate Hermes 3 8B experiment was still consuming hosted runner capacity. No TinyLlama generation speed is claimed until the run completes.

## Recovered higher-speed Petals result: BLOOM-560M on two peers

Run [52077187339](https://github.com/pirateal/MatrixFlow/actions/runs/52077187339) completed with all 24 remote blocks served by two independent peers:
- HTTP generation: 16 tokens, 9.571 s, **1.672 end-to-end tokens/s**, **1.739 decode-only tokens/s**.
- WebSocket generation: 8 tokens, 4.881 s, **1.639 end-to-end tokens/s**, **1.775 decode-only tokens/s**.
- Time to first token was approximately 0.54–0.55 s.

This is the earlier higher-speed result the project should preserve as its proven fast Petals reference. It used two worker peers, not four.

The four-peer BLOOM-560M run [52086577114](https://github.com/pirateal/MatrixFlow/actions/runs/52086577114) generated 8 tokens in 7.173 s (about **1.115 end-to-end tokens/s**) with all 24 blocks and all four workers confirmed. This directly shows that splitting this small model across four sequential peers reduced speed compared with two peers.

For a four-runner deployment where token speed is the priority, the best evidence-backed topology is therefore two Petals worker peers plus two additional runners for client/controller and warm standby or replica capacity. If all four machines must be active model peers, test a larger model such as BLOOM-3B or TinyLlama 1.1B and compare sustained decode speed; do not assume more peers are faster.

## Existing proven four-worker baseline: BLOOM-3B

Run [52095521857](https://github.com/pirateal/MatrixFlow/actions/runs/52095521857) completed a short distributed generation through four Petals CPU workers:
- Model: `bigscience/bloom-3b`
- Remote coverage: 30/30 transformer blocks across four peers.
- Four generated tokens.
- Time to first token: 2.292 s.
- Decode-only throughput: 1.116 tokens/s.
- End-to-end throughput: 0.803 tokens/s.
- The optional extended eight-token request failed with HTTP 500; do not treat it as a sustained 8-token benchmark.

This is the largest confirmed four-worker Petals model so far, but not the fastest model.

## BLOOM-560M scaling reference

Run [52087631670](https://github.com/pirateal/MatrixFlow/actions/runs/52087631670) generated 12 tokens using all 24 remote blocks:
- 1 peer: 2.006 end-to-end tokens/s.
- 2 peers: 1.917 end-to-end tokens/s.
- 4 peers: 1.198 end-to-end tokens/s.

This smaller model remains the current throughput reference, but the run was a different 1/2/4-peer setup and should not be directly equated with the four-worker BLOOM-3B setup.

## Why TinyLlama 1.1B next

- It is larger than BLOOM-560M while materially smaller than BLOOM-3B.
- It uses the Llama architecture already exercised by the Petals runtime.
- The earlier multi-model workflow's failure was a scheduling/route-readiness failure: worker logs show blocks loading only on the first peer, while other peer jobs exited after the client timed out. This is not a valid negative model-compatibility result.
- The dedicated workflow runs only one model, caps peer concurrency at four, and requests a longer 16-token sample.

## Acceptance criteria

1. All four worker jobs load their assigned blocks.
2. Client observes 22/22 remote blocks and exactly four worker peers.
3. Generation succeeds with at least 16 tokens.
4. Each worker records a successful span for every decode step.
5. Record time-to-first-token, decode-only tokens/s, end-to-end tokens/s, per-worker span timings, and generated text.
6. Compare against BLOOM-560M and BLOOM-3B only with matching prompt, output length, warm-up policy, and transport.

