# MatrixFlow six-hour GitHub-hosted runner pool

**Status:** implementation committed on matrixflow-three-architecture-lab; first run is triggered by the worker-pool source commit.

## Operating model

GitHub-hosted runners are not permanent machines, but the VM remains allocated for the entire active job. GitHub documents a six-hour maximum execution time for each GitHub-hosted job. When the job finishes, GitHub decommissions its VM.

MatrixFlow therefore uses a long-running worker process that stays active, polls the shared bus, records hardware inventory and exchanges small test packets for 345 minutes (5 hours 45 minutes). The workflow job timeout is 355 minutes, leaving startup and artifact-upload headroom. A scheduled workflow is configured every six hours to start the next worker cycle. The schedule can be delayed by GitHub, so uninterrupted 24/7 availability is best-effort, not guaranteed.

The workflow includes seven runner profiles:
- Ubuntu x86-64 standard
- Ubuntu ARM64 standard
- Ubuntu x86-64 slim
- Windows x86-64
- Windows ARM64
- macOS Apple Silicon
- macOS Intel

Each runner job runs independently and uploads its own inventory, heartbeat and peer-receipt logs as a workflow artifact.

## Inter-runner communication, first stage

The first transport is a GitHub issue-comment relay on issue #526. Every worker publishes a 1 KiB synthetic packet with sequence number and SHA-256 digest. Other workers poll the issue, verify the packet length and digest, and record acknowledgements.

This establishes that separate runner VMs can discover one another, exchange messages and verify payload integrity through a shared control-plane relay. It is not direct TCP/UDP connectivity between runner VMs. A second stage will test direct peer paths using an outbound tunnel or rendezvous/relay design, then compare direct and relayed latency and throughput.

The issue is public. Packets are synthetic only. Never put credentials, secrets or private workload data in this bus.

## Collection cadence

- Hardware inventory at worker startup and every 15 minutes.
- Peer polling approximately once per minute.
- New 1 KiB test packet approximately every three minutes.
- Worker logs and final peer-receipt summary uploaded as artifacts.
- Each run is tagged by its GitHub Actions run ID and runner profile.

## Triggering

- Pushes that modify the worker or its workflow on this research branch start a pool run.
- Manual workflow dispatch allows manual starts.
- The six-hour schedule runs only when this workflow is present on the repository default branch (main). The workflow must be merged to main for scheduled rolling cycles to activate.

## Limits and caveats

- Six hours is a hard maximum per GitHub-hosted job, not a reservation of the same physical host. Each new job gets a newly provisioned VM.
- Runner hardware and VM allocation may change between cycles; fingerprint every job.
- GitHub schedule events may be delayed. Concurrency prevents overlapping cycles for each runner profile, but a short gap can occur.
- Seven concurrent jobs are within the previously observed Free-plan standard-runner concurrency limit, subject to GitHub's current account/repository policy and runner availability.
- GitHub issue comments are a prototype message bus, not a high-throughput data plane. It is suitable for small control packets and discovery, not large tensor transfers.
