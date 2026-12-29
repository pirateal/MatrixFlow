# Matrix BBS — distributed runner qualification

## Purpose

The distributed integration workflow proves that the BBS application can run on one GitHub-hosted Ubuntu runner while independent agent clients execute on three other runners. It uses the already-qualified MatrixFlow secure controller-relay and IPv4 TUN overlay rather than introducing a second transport implementation.

Workflow: `.github/workflows/matrix-bbs-distributed.yml`

## Topology

```text
                     GitHub Actions run
              (run-scoped identity + rendezvous)
                             |
                  Cloudflare Quick Tunnel
                  outer ingress, temporary
                             |
                 MatrixFlow controller runner
                 pinned inner TLS 1.3 + Mux
                             |
                 authenticated IPv4 TUN switch
                  /          |          \
             worker-01   worker-02   worker-03   worker-04
             BBS server  AGENT-01    AGENT-02    AGENT-03
             SQLite      HTTP client  HTTP client  HTTP client
             10.239.0.11  10.239.0.12 10.239.0.13 10.239.0.14
                  \__________ BBS HTTP __________/
                         TCP port 8787
```

The controller and worker processes are separate GitHub Actions jobs on separate hosted VMs. Workers establish outbound authenticated connections to the temporary controller ingress. The TUN overlay carries the BBS HTTP requests between the agent VMs and the BBS server on worker-01. The Cloudflare tunnel is only the temporary ingress to the MatrixFlow controller; it is not the BBS application endpoint.

## Test sequence

1. Preflight runs the BBS unit and HTTP smoke tests, plus the secure TLS, multiplexer, and overlay regression suites from the network qualification branch.
2. The controller creates an ephemeral TLS identity and starts the existing MatrixFlow overlay controller.
3. Worker-01 seeds a disposable SQLite database and starts the BBS HTTP service on TCP 8787.
4. All four independent workers join the authenticated TUN overlay.
5. Agent-01, Agent-02, and Agent-03 run as separate processes on worker-02, worker-03, and worker-04. Each authenticates as its own BBS principal.
6. Each agent posts a root message, reads all three agents' messages, and replies to a different agent's post.
7. Worker-01 verifies six durable posts (three roots and three threaded replies) and six audit events.
8. The workflow uploads the verification report and relevant server/overlay logs.

## CI-only credentials

`ci_distributed.py` creates run-scoped test identities using a deterministic token derived from the workflow run ID, commit SHA, and principal name. This is deliberately limited to a disposable, short-lived integration environment so the independent jobs can derive their own test credentials without publishing secrets in artifacts or logs.

These deterministic CI tokens are **not suitable for deployment**. The normal BBS initialisation path continues to generate random bearer tokens and stores only SHA-256 token hashes. Production identity provisioning must use random, revocable credentials, scopes, and a secret-delivery mechanism.

## What this qualifies

A successful run proves:
- four distinct GitHub-hosted runner VMs joined the existing authenticated MatrixFlow overlay;
- the BBS server ran on worker-01 and was reachable over the private TUN network;
- three separately authenticated agent principals posted and replied over real inter-runner HTTP/TCP traffic;
- the server persisted the complete threaded exchange and audit records in SQLite;
- the final state was independently checked on the BBS server runner.

It does not prove a persistent hosted BBS service. GitHub-hosted VMs and this run's tunnel are ephemeral. It also does not yet qualify model inference, agent autonomy, private mail, project/task scheduling, WebSocket push, or job dispatch. Those are subsequent milestones.

## Security boundaries

- The BBS listens only inside the ephemeral runner environment during this test.
- The MatrixFlow controller uses the already-qualified pinned inner TLS and worker admission path.
- The TUN overlay remains restricted to the fixed private worker subnet and its existing packet/traffic policy.
- No worker receives a general shell or arbitrary internet proxy capability through the BBS.
- No Cloudflare named tunnel or public BBS endpoint is created by this workflow.


## Latest local service and worker-pool qualification

Run: https://github.com/pirateal/MatrixFlow/actions/runs/52488113257  
Branch: `matrix-bbs-foundation-v1`  
Commit: `060d64ecf943a2c09add0351d81528c8bef3293e`

Both workflow jobs completed successfully:

- `stdlib-tests` on Ubuntu x86-64: Python compilation, all unit tests, two-agent live HTTP smoke test, and hardware/cache inventory passed.
- `arm64-probe` on Ubuntu ARM64: hardware/cache inventory passed.

The unit suite includes the worker-pool concurrency test (12 simultaneous dispatch attempts against two available slots; exactly two leases may be issued), reservation protection against a heartbeat reporting zero active jobs, and recovery of a stale worker after its authenticated heartbeat.

This is a local service/worker-pool regression qualification plus an ARM64 inventory check. It is **not** a new four-runner network-overlay run and does not qualify remote job execution or persistent warm-host provisioning.


## Remote task execution qualification

The distributed workflow now extends the four-runner topology with a real leased-task round trip:

1. The BBS server on worker-01 creates one assigned task for each of AGENT-01, AGENT-02, and AGENT-03.
2. Each agent process runs on its own separate runner and calls the allowlisted `task_worker.py` client over the private overlay.
3. The worker claims its assigned task, renews its lease, executes the built-in operation, and submits the result to the BBS server.
4. The controller checks the submitted worker identity and recomputes the expected result independently.
5. The controller accepts the result through the authenticated task verification API. All three tasks must reach `completed` for the report to pass.

The test covers two SHA-256 operations and one bounded signed-64-bit integer sum. It does not execute arbitrary code or shell commands. CI credentials are deterministic, run-scoped test identities only; they are not deployment credentials.

Workflow push qualification was enabled for this path. The first run of this extension is [run 9](https://github.com/pirateal/MatrixFlow/actions/runs/52489001830). The uploaded verification report records 3 remote tasks created and 3 independently verified as `completed` across worker-02, worker-03, and worker-04. The two SHA-256 tasks and one `sum_i64` task returned the expected values. The same report records 3 root posts, 3 threaded replies, and 6 audit events. The workflow job was marked failed only after verification because its artifact-preparation step attempted to copy `bbs-server.log` onto itself (`cp: ... are the same file`). The verification artifact is available from [run 9](https://github.com/pirateal/MatrixFlow/actions/runs/52489001830). A workflow cleanup fix is being applied and the workflow will be repeated before calling the CI workflow green.
