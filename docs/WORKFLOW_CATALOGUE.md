# Workflow Catalogue

The branch contains the following copied GitHub Actions workflow definitions. Original experiment paths and workflow names are retained. Review each workflow's inputs, network assumptions and secrets before running it.

## Hardware and resource discovery

- `.github/workflows/matrixflow-cache-cohort.yml`
- `.github/workflows/matrixflow-cache-fabric.yml`
- `.github/workflows/matrixflow-runner-fabric.yml`
- `.github/workflows/mfhf-github-runner-hardware-scout.yml`
- `.github/workflows/mhrf-hardware-discovery.yml`

## Transport, messaging and protocol

- `.github/workflows/matrixflow-all-to-all-tcp-load.yml`
- `.github/workflows/matrixflow-all-to-all-tcp-mesh.yml`
- `.github/workflows/matrixflow-cloudflare-bidirectional.yml`
- `.github/workflows/matrixflow-direct-ipv6-tcp.yml`
- `.github/workflows/matrixflow-direct-runner-tcp.yml`
- `.github/workflows/matrixflow-directional-adaptive-credit.yml`
- `.github/workflows/matrixflow-directional-memory-fabric.yml`
- `.github/workflows/matrixflow-directional-window-sweep.yml`
- `.github/workflows/matrixflow-four-cpu-all-to-all.yml`
- `.github/workflows/matrixflow-framed-peer-compute-mesh.yml`
- `.github/workflows/matrixflow-framed-task-scheduler-recovery.yml`
- `.github/workflows/matrixflow-framed-tcp-workers.yml`
- `.github/workflows/matrixflow-github-native-bidirectional.yml`
- `.github/workflows/matrixflow-github-native-four-runner.yml`
- `.github/workflows/matrixflow-live-artifact-mailbox.yml`
- `.github/workflows/matrixflow-native-wan-benchmark.yml`
- `.github/workflows/matrixflow-peer-tcp-probe.yml`
- `.github/workflows/matrixflow-peer-to-peer-tcp-mesh.yml`
- `.github/workflows/matrixflow-persistent-duplex-tcp.yml`
- `.github/workflows/matrixflow-reverse-peer-probe.yml`
- `.github/workflows/matrixflow-reverse-tcp-relay.yml`
- `.github/workflows/matrixflow-tailscale-peer-tcp.yml`
- `.github/workflows/matrixflow-tcp-protocol-tests.yml`
- `.github/workflows/matrixflow-tcp-reconnect-recovery.yml`
- `.github/workflows/matrixflow-three-runner-tcp-fabric.yml`
- `.github/workflows/matrixflow-two-runner-fabric-v2.yml`
- `.github/workflows/mf-drp-direct-4096.yml`
- `.github/workflows/mf-drp-direct-tunnel-smoke.yml`
- `.github/workflows/mhrf-phase4-direct-tcp.yml`
- `.github/workflows/plain-tcp-fp4-baseline.yml`

## Distributed compute, FP4 and MatrixFlow tiles

- `.github/workflows/matrixflow-16-worker-fp4-stress.yml`
- `.github/workflows/matrixflow-6d-recovery-lab.yml`
- `.github/workflows/matrixflow-avx2-communication.yml`
- `.github/workflows/matrixflow-cpu-lattice-lab.yml`
- `.github/workflows/matrixflow-distributed-fp4-matrix-lab.yml`
- `.github/workflows/matrixflow-eight-worker-distributed-compute.yml`
- `.github/workflows/matrixflow-eight-worker-raw-tcp.yml`
- `.github/workflows/matrixflow-pass50-partition-compare.yml`
- `.github/workflows/mf-drp-distributed-int4.yml`
- `.github/workflows/mf-drp-homogeneous-4096.yml`
- `.github/workflows/mf-drp-homogeneous-cohort.yml`
- `.github/workflows/mf-drp-silicon-bench.yml`

## Open Distributed Computer and Virtual Integrated Circuit

- `.github/workflows/matrixflow-virtual-circuit.yml`
- `.github/workflows/open-distributed-computer.yml`

## AI model serving

- `.github/workflows/matrixflow-petals-four-peer.yml`
- `.github/workflows/matrixflow-petals-hermes3-staged-controller-v2.yml`
- `.github/workflows/matrixflow-petals-hermes3-staged-controller-v3.yml`
- `.github/workflows/matrixflow-petals-hermes3-staged-controller-v4.yml`
- `.github/workflows/matrixflow-petals-hermes3-staged-controller-v5.yml`
- `.github/workflows/matrixflow-petals-hermes3-staged-controller-v6.yml`
- `.github/workflows/matrixflow-petals-hermes3-staged-worker-v2.yml`
- `.github/workflows/matrixflow-petals-hermes3-staged-worker.yml`

## Desktop and remote media

- `.github/workflows/matrixflow-remote-media-baseline.yml`
- `.github/workflows/matrixflow-remote-media-transfer.yml`
- `.github/workflows/matrixflow-xfce-desktop.yml`

## Other hardware and relay qualification

- `.github/workflows/mhrf-phase3-relay-v2.yml`
- `.github/workflows/mhrf-phase3-relay-v3.yml`
- `.github/workflows/mhrf-phase3-relay-v4.yml`
- `.github/workflows/mhrf-phase3-relay.yml`
- `.github/workflows/mhrf-rdma-qualification.yml`

## Other imported workflows

- `.github/workflows/matrixflow-two-cpu-messaging-lab.yml`

## Dispatch limitation

These workflow files currently exist only on the `runner-platform` branch. GitHub requires a `workflow_dispatch` workflow to exist on the repository's default branch before it can receive manual dispatch events. The default branch remains `main` to protect the original MatrixFlow project. Move this standalone tree to a new repository and set its project branch as default to activate the full Actions interface.


## Project-branch portability

The Open Distributed Computer and Virtual Integrated Circuit workflows originally pinned their checkout to `matrixflow-two-runner-fabric-v2`. Those hard-coded checkout refs have been removed so they use the branch/ref that launches the workflow. Existing source-branch filters in some `push` triggers are retained; update those filters to the destination default branch if automatic push-triggered testing is wanted after migration.

The two four-runner GitHub-native workflows are included but are not validated yet. Their latest observed runs on the source MatrixFlow main branch failed before jobs were listed; see [VALIDATION_STATUS.md](VALIDATION_STATUS.md).


## Hosted model chat

- `.github/workflows/matrixflow-ollama-chat.yml` — CPU-only Ollama model service with authenticated rolling browser chat and Cloudflare Tunnel. Requires `CLOUDFLARE_TUNNEL_TOKEN` and `CHAT_ACCESS_PASSWORD`; current runs stopped at secret validation.
