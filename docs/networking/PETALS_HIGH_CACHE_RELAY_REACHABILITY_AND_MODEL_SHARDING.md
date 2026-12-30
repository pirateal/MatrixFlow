# Petals high-cache relay reachability and model sharding

**Date:** 2026-12-30  
**Branch:** `matrixflow-high-cache-petals-relay-aware-v1`

## Objective

Run Petals distributed inference across four high-cache primary machines, with four matching Xeon workers held as warm standbys. The target model is `NousResearch/Hermes-3-Llama-3.1-8B`, split across four CPU workers.

The deployment separates three independent questions:

1. Can the eight high-cache workers be acquired and retained?
2. Can a worker establish a reachable Petals/libp2p data-plane path?
3. Can the four workers execute the model and generate tokens?

A successful cache acquisition or DHT discovery is not proof of an established peer data path.

## Hardware cohort

The acquisition workflow selects eight distinct GitHub-hosted Intel Xeon 6975P-C VMs, each reporting 480 MiB guest-visible L3 cache.

- Four workers are assigned to the active inference pool.
- Four workers are retained as warm standby.
- Aggregate L3 across the eight separate cache domains: 3,840 MiB (3.75 GiB).
- Each runner is an independent machine and cache domain; this is not a shared 3.75 GiB cache.

The exact physical NIC model and physical CPU package topology are not captured by the runner reports. The cache capacity is guest-visible L3 as reported by the acquisition probe.

## Model and layer plan

Preflight passed for:

- Model: `NousResearch/Hermes-3-Llama-3.1-8B`
- Architecture: Llama
- Transformer blocks: 32
- Hidden size: 4096
- Four indexed weight shards
- FP32 in-memory parameter estimate: approximately 32 GB across the four workers

Layer allocation:

| Worker slot | Transformer layers | Indexed weight files |
|---|---:|---|
| 0 | 0–7 | shard 1 |
| 1 | 8–15 | shards 1 and 2 |
| 2 | 16–23 | shards 2 and 3 |
| 3 | 24–31 | shards 3 and 4 |

Three of the four indexed weight files are needed by two workers. Under this layout, seven shard-file downloads are requested across the four workers for four unique files. If shard sizes are similar, that is three duplicated downloads, or 75% extra download traffic over a one-copy-per-shard baseline. This motivates a content-addressed MatrixFlow model-shard cache and verified peer-to-peer file distribution.

The estimate above is FP32 model memory, not a measured Hugging Face checkpoint download size.

## Verified networking results

### Local kernel WireGuard hub benchmark

The integrated local Linux namespace benchmark, recorded in [the WireGuard throughput report](MATRIXFLOW_ROUTED_WIREGUARD_THROUGHPUT_AND_HARDWARE.md), measured approximately 1.98–2.14 Gbit/s in each direction using four iperf3 TCP streams.

That benchmark used three network namespaces, a Linux bridge and veth interfaces on one Ubuntu 24.04 x86-64 runner. It is not a measurement between separate GitHub-hosted VMs.

### Direct WireGuard on separate high-cache runners

Two separate high-cache cohort attempts configured the MatrixFlow WireGuard peer reconciler and attempted real handshakes:

- Run [52728000107](https://github.com/pirateal/MatrixFlow/actions/runs/52728000107)
- Run [52729383136](https://github.com/pirateal/MatrixFlow/actions/runs/52729383136)

Both attempts recorded zero successful worker-to-router handshakes. The router interface and peer configuration could be created, but no authenticated WireGuard data-plane connection was established between the separate runner VMs.

This is consistent with the earlier eight-node direct UDP mesh failures. A public STUN mapping or outbound public IPv4 address does not prove that another hosted runner can send inbound UDP to that mapping.

### Petals DHT discovery versus actual peer reachability

Run [52729383136](https://github.com/pirateal/MatrixFlow/actions/runs/52729383136) completed model preflight and acquired the eight-node high-cache cohort. The four selected primary workers were candidates `001`, `005`, `010`, and `021`.

The Petals client successfully discovered:

- `REMOTE_BLOCK_COVERAGE=32/32`
- `REMOTE_WORKER_COUNT=4`

However, all four primary worker P2P nodes reported zero visible relay circuits. The client then failed when dialing worker peer `12D3KooWDXehpDmEVnzzfY96QVKGrMHjAt46vFeQiBAFDWzoQuYj` (candidate `021`). No token generation completed, so this run has no valid tokens-per-second result.

A previous attempt, run `52728000107`, showed that reachability varies by runner: three primary candidates reported 5–6 Petals relay circuits, while one reported zero and timed out when the workflow required a circuit. This demonstrates why cache-only round-robin selection is insufficient for the active Petals pool.

## Relay-aware worker selection

The new workflow `.github/workflows/matrixflow-high-cache-petals-relay-aware.yml` adds a relay qualification phase for all eight acquired high-cache workers.

1. Install the pinned Petals/Hivemind runtime on each selected worker.
2. Create a P2P node using the same Petals bootstrap peer and static relay set as the inference workers.
3. Measure visible `/p2p-circuit` addresses, peer count and probe duration.
4. Publish one run-scoped relay qualification artifact per worker.
5. Wait until all eight relay reports are present.
6. Rank candidates by circuit count, then peer count, then worker ID.
7. Assign the best four relay-qualified workers as primary and the remaining four as warm standby.
8. Run the direct WireGuard diagnostic on the selected primary set.
9. Require actual remote block coverage and generation from the Petals client.

If fewer than four workers can reserve a Petals relay circuit, the workflow fails before model serving rather than pretending that DHT discovery is a working data path.

This selection policy preserves the four-primary/four-standby design while making active worker selection aware of both cache capacity and network reachability.

## Prior Petals token-speed baselines

These are earlier CPU Petals tests on ordinary hosted runners, not the new 480 MiB L3 cohort:

| Model / topology | Generation speed |
|---|---:|
| BLOOM-560M, one worker | 2.01 tokens/s |
| BLOOM-560M, two workers | 1.92 tokens/s |
| BLOOM-560M, four workers | 1.20 tokens/s |
| BLOOM-1B1 BF16, two workers | 1.46 tokens/s |
| Earlier four-peer BLOOM-560M run | 0.99 tokens/s |

They are useful baselines, but they do not establish the speed of Hermes 3 8B on the high-cache workers.

## Next engineering gates

1. Complete the relay-aware eight-worker selection and confirm four workers with usable circuits.
2. Complete Hermes 3 8B remote RPCs, integrity checks and token generation; record prefill, decode tokens/s, end-to-end tokens/s and latency separately.
3. Add a P2P-relay-carried WireGuard transport if direct UDP remains blocked. The outer transport would be an outbound libp2p stream through the already-used Petals relay network, with WireGuard datagrams carried inside it. This must be benchmarked separately from direct UDP WireGuard.
4. Add a content-addressed model-shard cache. Download each unique shard once, transfer verified copies to workers that need them, and compare external download bytes, peer-transfer throughput, startup time and SHA-256 integrity.
5. Test BLOOM-1B1 and a larger supported BLOOM/Llama model on the relay-qualified high-cache pool.
6. Only report token speeds after all required blocks are reachable and an actual generation request completes.

## Current conclusion

The local Linux WireGuard kernel data plane is fast. The unresolved problem is reachability between ephemeral GitHub-hosted runner VMs. Petals DHT discovery can find all model blocks even when the corresponding peers cannot be dialed. The next workflow therefore selects workers by measured relay-circuit availability before assigning the four active model shards.
