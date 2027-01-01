# MatrixFlow Service Swarm — Persistent Configuration Integration

## Status

The GitHub-backed state store is integrated into the mobile service swarm on
`matrixflow-swarm-persistent-state-v1`. The controller bootstraps two Git
branches, publishes the tracked non-secret seed configuration, and exposes
sanitized storage health at `GET /api/v1/storage`. Workers access state only
through the existing authenticated `pool-control` MuxTunnel stream.

## Startup sequence

1. The service controller starts the GitHub branch store and creates the two
   state branches if needed.
2. It publishes files from `experiments/hardware_pool/swarm-config/` below
   `swarm/config/`, requiring acknowledgements from both replicas.
3. Each worker authenticates to the controller over the existing reverse-link
   and pinned inner-TLS protocol.
4. Before claiming work, each worker lists `swarm/config/`, verifies each
   object exists identically in both branches, and restores it to
   `$RUNNER_TEMP/matrixflow-config`.
5. A missing or unreplicated required configuration fails worker startup
   instead of silently starting with incomplete configuration.

## Service API

- `GET /api/v1/status`: worker inventory, pool state, and sanitized storage
  configuration metadata.
- `GET /api/v1/storage`: storage backend and two replica branch names only.
- `GET /api/v1/health`: service health.
- Browser-facing POST remains disabled. Configuration writes are performed by
  the controller's startup seeding or an authenticated worker using the
  existing pool-control RPC; the dashboard does not expose arbitrary writes.

## Configuration and credentials

Default state repository is the MatrixFlow repository. For private state, set
GitHub repository variable `MATRIXFLOW_STATE_REPOSITORY` to
`owner/private-state-repo` and repository secret `MATRIXFLOW_STATE_TOKEN`
to a narrowly scoped token with Contents read/write access to that repository.
The controller receives this credential; worker jobs do not.

The default seed directory is
`experiments/hardware_pool/swarm-config/`. It is intentionally non-secret.
Worker restore is enabled in the live swarm workflow and requires both replicas
to verify before the worker claims tasks.

## Current limits and caveats

- Maximum object size: 40 KiB.
- This is a bounded configuration/state object service, not a mounted shared
  filesystem or bulk checkpoint service.
- The two replicas are branches in one GitHub repository. They protect against
  branch/object mismatch and partial writes, but not an account or repository
  outage. Independent failure-domain replication is a future step.
- GitHub API rate limits and commit-per-object overhead make this suitable for
  configuration and small recovery metadata, not frequent telemetry.
- Only filename-based secret exclusions are implemented. Review content before
  publishing; do not store credentials, private keys, access tokens, or
  confidential values in a public repository.
- The live preview's controller and network relay are ephemeral. Stored
  configuration persists after runner shutdown, but network access resumes when
  a new controller is launched.

## Qualification

The integration workflow runs on this branch and performs local compile/unit
preflight followed by the live eight-worker swarm preview. It must demonstrate
that the controller seeds the configuration, each worker restores it before
work, and all existing pool tests remain green.
