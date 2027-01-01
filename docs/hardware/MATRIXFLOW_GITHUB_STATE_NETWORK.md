# MatrixFlow GitHub State Store over the authenticated network

## Goal

Persist non-secret MatrixFlow configuration and small recovery objects in GitHub,
then let newly launched MatrixFlow servers retrieve them through the existing
authenticated MatrixFlow reverse-link and MuxTunnel fabric. GitHub credentials
remain on the controller; workers never receive a repository write token.

## Storage layout

The controller uses two Git branches in the configured state repository:

- `matrixflow-state-primary`
- `matrixflow-state-mirror`

Objects are stored under `objects/<key>` so original configuration filenames and extensions are preserved. Each envelope contains a schema
version, logical key, base64 payload and SHA-256 digest. The controller writes
the primary first and then the mirror. A write is reported protected only after
both writes succeed. `verify` compares both copies; reads prefer primary and
fall back to mirror.

The two branches are two logical replicas in one GitHub repository. They are
not independent infrastructure failure domains. A repository/account-level
failure can affect both. This meets the selected two-copy GitHub design as a
first implementation, not a full disaster-recovery guarantee.

## Network access

The existing `pool-control` stream gains bounded operations:

- `state_put`: write a key and base64 payload to both replicas.
- `state_get`: retrieve a key and its digest.
- `state_list`: enumerate keys below a prefix.
- `state_verify`: compare the two replicas.

The controller authenticates workers using the existing MuxTunnel source
identity and handles all GitHub API access. No new public listener, arbitrary
shell, or second network stack is introduced.

## Configuration

Controller environment:

- `GITHUB_TOKEN`: GitHub token supplied by Actions.
- `GITHUB_REPOSITORY`: defaults the state repository to the current repository.
- `MATRIXFLOW_STATE_REPOSITORY`: optional separate repository override.
- `MATRIXFLOW_STATE_PRIMARY_BRANCH`: optional primary branch name.
- `MATRIXFLOW_STATE_MIRROR_BRANCH`: optional mirror branch name.

The Actions controller needs `contents: write`; workers need no GitHub contents
permission. The controller bootstraps both branches if they do not exist.

## Security and size limits

The current implementation caps each object at 40 KiB to fit the existing 64 KiB RPC frame and rejects unsafe
relative paths. RPC frames remain bounded to 64 KiB, so larger files must be
chunked in a later protocol revision. GitHub repository contents are visible
according to repository visibility. The existing MatrixFlow repository is
public: do not store passwords, API keys, private certificates, tokens, or
other secrets here. Store only non-secret configuration until a private
state repository or client-side authenticated encryption is configured.

## Durability semantics

A successful `state_put` means both branch writes returned successfully.
If primary succeeds and mirror fails, the operation returns an error; the
primary may contain the newer object and should be reconciled with
`state_verify`/a later repair operation. GitHub API rate limits and transient
conflicts are possible. This is a small-object configuration/state store, not
a high-throughput filesystem, database, object store or shared POSIX mount.

## Qualification boundary

Unit tests validate key safety, size limits, SHA-256 verification, mirror
agreement and mirror fallback. Hosted cross-architecture tests validate the
Python client/protocol on Ubuntu x86-64 and ARM64. A full end-to-end hosted
network test is required before treating remote configuration handoff as
operationally qualified.


## Worker configuration handoff

The worker CLI can restore or publish a directory over the authenticated pool-control stream.

Restore on a newly launched worker:

```bash
python experiments/hardware_pool/pool_fabric.py worker \
  --worker-id pool-worker-5 \
  --restore-config-prefix shared-config/ \
  --restore-config-dir ./matrixflow-config
```

Publish reviewed, non-secret configuration from an existing worker:

```bash
python experiments/hardware_pool/pool_fabric.py worker \
  --worker-id pool-worker-1 \
  --publish-config-dir ./matrixflow-config \
  --config-prefix shared-config/
```

Restore happens immediately after authenticated registration, before the worker begins its task loop. Publishing writes each file to both branches and fails if the two-replica acknowledgement is not obtained. Files larger than 40 KiB are rejected in this first bounded-RPC version. Common secret filenames (.env*, token/credential/secret names, private-key and certificate bundles) are skipped, but this is only a filename filter, not secret detection. Review configuration contents before publishing.

For confidential configuration, create a separate private GitHub state repository and set the repository secret MATRIXFLOW_STATE_TOKEN to a narrowly scoped token with Contents read/write access to that private repository. Set MATRIXFLOW_STATE_REPOSITORY=owner/private-state-repo. Never put the token inside the state repository or worker configuration.


## Hosted end-to-end configuration handoff PASSED — 2027-01-01

[GitHub Actions run 53111550920](https://github.com/pirateal/MatrixFlow/actions/runs/53111550920) completed successfully with all 13 jobs green. The test used the existing authenticated MatrixFlow reverse-link/MuxTunnel network and two temporary controller generations.

- x86-64 `pool-worker-1` published one non-secret configuration file to the GitHub state service.
- ARM64 `pool-worker-5` waited for the run-scoped key to appear and for both replicas to verify, then restored the file to its local runner directory.
- The worker job compared the restored file byte-for-byte with its expected source; the step passed.
- The state object exists in both `matrixflow-state-primary` and `matrixflow-state-mirror` with identical Git blob SHA `6b5da8766596a7aa4a795dca1fddc3dfefb2f5f5`.
- The separate worker state RPC smoke test passed `state_put`, `state_get` and `state_verify`.
- Controller generation 2 rejoined the pool and completed its post-takeover task; all eight worker jobs and both architecture qualification jobs passed.

This demonstrates cross-runner, cross-architecture configuration handoff through MatrixFlow's authenticated network, backed by two GitHub branch copies. It is still a bounded configuration object service rather than a mounted shared filesystem. The temporary Quick Tunnel in the qualification is not a permanent always-on endpoint; the controller must be running for workers to access the service.
