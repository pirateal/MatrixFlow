# MatrixFlow rolling GitHub-runner handoff pilot

## Goal

Acquire a fresh GitHub-hosted x64 and ARM64 runner every 10 minutes, verify that each replacement has received and hash-checked its predecessor's final checkpoint, and only then let the predecessor retire. The first pilot is deliberately limited to synthetic 4 KiB checkpoints.

## Protocol

1. Generation 0 starts two independent standard hosted jobs: Ubuntu x64 and Ubuntu ARM64.
2. The x64 worker uses its repository-scoped GITHUB_TOKEN to dispatch the next workflow generation after 600 seconds.
3. Each new worker requests handoff from the same-architecture predecessor.
4. The predecessor freezes its checkpoint and publishes draining.
5. The replacement copies the checkpoint, verifies its length and SHA-256, and publishes ready.
6. The predecessor verifies the replacement acknowledgement and only then publishes retired and exits.
7. The replacement waits for retired before becoming active. A missing or invalid acknowledgement fails closed.
8. For a finite test, the final generation holds for 12 minutes and exits cleanly. Set max_generations=0 for a continuous chain.

## Control and data path in this pilot

The test uses public issue #526 as a temporary rendezvous and synthetic-checkpoint transport. It carries only generated test bytes and metadata. It is not the MatrixFlow secure overlay, not a production database, and not RAID. The next phase should move checkpoint transfer over the already-qualified authenticated MatrixFlow transport and retain a durable checkpoint/manifest outside ephemeral runner disks.

## Important guarantees and limits

- The replacement is a different GitHub-hosted job/VM; no physical machine identity is assumed.
- The old worker retires only after a successor SHA-256-verified acknowledgement.
- The pilot tests per-architecture state handoff, not a replicated quorum across all nodes.
- A 4 KiB synthetic checkpoint test does not establish zero data loss for arbitrary application data.
- GitHub workflow dispatch starts the next generation after a 10-minute interval; actual runner startup can be delayed by queue availability.
- A continuous chain is best-effort and must monitor dispatch failures, runner queue delays, and missing peers.
- No workflow is merged to main by this experiment.

## Qualification criteria

A successful three-generation test must show, for both x64 and ARM64:
- generation 0 and 1 acquired before their predecessor retires;
- predecessor draining with a final checkpoint hash;
- replacement ready with the same hash;
- predecessor retired only after the acknowledgement;
- replacement active only after predecessor retirement;
- generation 2 completes its terminal hold;
- no invalid checkpoint, missing handoff, or unexpected job cancellation.


## API-rate-limit correction

The first hosted qualification passed all four local protocol unit tests but both live workers stopped when GitHub returned HTTP 403 for the installation API rate limit. The original 8-second polling and 20-second heartbeat generated excessive issue-comment reads and writes. The next pilot revision reduces state polling to 30 seconds, heartbeats to 120 seconds, and synthetic checkpoint refreshes to 120 seconds. This lowers API pressure but does not turn issue comments into a suitable production control plane. Qualification must still verify that the lower polling interval completes a full three-generation handoff on both architectures. If rate limiting persists, stop using issue comments for live state and move coordination to the authenticated overlay transport.
