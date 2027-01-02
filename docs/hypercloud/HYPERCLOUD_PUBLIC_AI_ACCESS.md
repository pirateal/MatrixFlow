# HyperCloud public AI access — GitHub runner architecture

Status: runner preflight and scoped AI gateway code are implemented and passing CI security tests. The gateway has not been deployed publicly. No public endpoint, Cloudflare Tunnel, DNS route, production AI credential, or SSH account has been created.

## Operating model

This deployment uses only:
- GitHub-hosted Actions runners as **ephemeral compute sessions**;
- Cloudflare Free services for the public edge and tunnel connectivity;
- MatrixFlow code in this repository for orchestration and policy.

There is no persistent VM or always-on origin in this design. GitHub-hosted
runners are disposable and each job has a hard execution limit. A runner's local
workspace and processes disappear when its job ends. Therefore HyperCloud is
available only while a requested runner session is active; reconnecting requires
a new session. Do not describe this as a persistent server.

The workflow `.github/workflows/matrixflow-hypercloud-runner-preflight.yml` inventories Ubuntu 24.04 x86-64 and ARM64 runner hardware. The latest combined qualification passed both architecture checks and the gateway security tests. The separate `.github/workflows/matrixflow-hypercloud-ai-gateway-tests.yml` also runs the gateway tests. These workflows are read-only, use `contents: read`, receive no secrets, and do not open a tunnel.

## Implemented gateway (not yet public)

`experiments/hypercloud/ai_gateway.py` provides a loopback-only HTTP API with per-identity SHA-256 token verification, independent scopes, identity-bound task reads, strict task-type and payload allowlists, and a SQLite queue. `provision_ai_identity.py` creates a random one-time API token and stores only its SHA-256 digest in a mode-0600 identity file. The token is printed once; it is not committed.

The current queue accepts only `matrixflow.health_check`, `matrixflow.fp4_truth_table`, and `matrixflow.cpu_benchmark` requests. It does not yet dispatch them to GitHub runners or execute them. A queued response explicitly reports that no runner is attached. There is no arbitrary shell or workflow-dispatch endpoint. Five security tests cover authentication, scopes, task identity isolation, disabled identities, and command/task allowlisting.

## Public topology — target, not yet deployed

- The AI client connects to a named public HTTPS API hostname through Cloudflare.
- Cloudflare Tunnel connector runs outbound from the active Actions job; no
  inbound runner ports are opened.
- A small AI gateway authenticates each AI identity independently, enforces
  scopes/quotas, and forwards only approved MatrixFlow task requests.
- An SSH hostname, if enabled, terminates inside a per-session restricted
  workspace, never on the GitHub runner host itself.
- When the job expires or is cancelled, the tunnel and session are torn down.
  The AI must request a new session to continue.

Cloudflare Tunnel supports publishing HTTP and SSH/TCP services. SSH clients
need the appropriate client-side Cloudflare tooling and policy. Verify the
current Cloudflare Free plan limits and Access service-token behavior before
choosing the headless AI authentication method; do not assume a browser login
flow works for an unattended agent.

## Security boundary

Do not expose `experiments/hypercloud/server.py` directly to the public Internet.
Its current GET routes `/`, `/api/status`, and `/api/vms` are unauthenticated;
VM POST routes use one shared bearer token. This is not a multi-AI identity or
authorization model.

Do not give an external AI GitHub credentials, Actions write permission, a
Cloudflare account token, a tunnel-management token, or repository secrets.
The external AI must not be able to dispatch arbitrary workflows, choose a
runner shell command, modify workflow files, or access another AI's workspace.

A public repository workflow must never execute untrusted pull-request code in
a job that has secrets. Keep privileged session orchestration separate from
untrusted build/test jobs, use least-privilege workflow permissions, and pin
third-party Actions to reviewed commit SHAs.

## Identity and capability model

Create one independent identity per AI integration. Each identity receives:
- a unique API credential, stored as a hash and displayed only once;
- explicit scopes, expiry, rate/concurrency limits, and immediate revocation;
- a separate SSH public key if SSH is enabled;
- an isolated per-session workspace and resource budget;
- audit records attributed to that identity.

API and SSH credentials are separate. Never share the human administrator
identity, a global SSH private key, or the existing VM control token.

The initial AI API should expose only:
- `status:read`
- `nodes:read`
- `services:read`
- `sessions:request`
- `tasks:submit`
- `tasks:read`

Task submission must map to an explicit allowlist of MatrixFlow service/task
types and validate payload size, architecture, resource budget, and time limit.
Do not expose arbitrary shell execution, runner-host filesystem access, Docker
socket access, sudo, raw database access, worker registration, or VM
administration to ordinary AI identities.

## SSH isolation requirements

SSH is an optional convenience, not a route to the runner host. If implemented,
it must enter a separate restricted environment with:
- no sudo, no root login, no password authentication;
- no Docker/container runtime socket or host process namespace;
- no host mounts other than that identity's dedicated workspace;
- no agent, TCP, or X11 forwarding;
- per-session host keys and per-AI authorized public keys;
- CPU, memory, process, disk, and session-time limits.

A normal container on a shared GitHub-hosted runner is not automatically a
strong security boundary against hostile code. Before enabling interactive SSH
for an external, untrusted AI, qualify a stronger isolation mechanism or limit
the AI to the scoped task API. Never expose a general-purpose shell on the
runner host.

## Session lifecycle

1. An operator-approved controller validates the AI identity and requested
   architecture/session budget.
2. The controller starts a fixed, reviewed workflow/job; the AI cannot supply
   workflow YAML, shell commands, or arbitrary Actions inputs.
3. The runner establishes an outbound Cloudflare Tunnel using a secret supplied
   only to that trusted job.
4. The gateway registers the short-lived session and issues a narrowly scoped,
   expiring session credential to the requesting AI through a protected channel.
5. The AI submits allowlisted work or connects to its isolated workspace.
6. Job timeout, cancellation, quota exhaustion, or revocation closes the tunnel
   and destroys the ephemeral workspace.

The session controller must not log secrets. Missing or malformed credentials,
unknown identities, expired sessions, duplicate identity records, and quota
violations must fail closed.

## Rollout sequence

1. Run the two-architecture preflight workflow and record actual runner CPU,
   memory, architecture, and image details.
2. Implement the scoped gateway, identity store, session registry, and audit
   tests on this isolated branch.
3. Verify Cloudflare Free plan capabilities and choose a headless per-AI
   authentication design before creating any public route.
4. Add an operator-only session launcher with fixed workflow inputs and
   explicit allowlists; do not expose workflow dispatch to AI identities.
5. Add an outbound tunnel only after authentication and lifecycle tests pass.
6. Qualify API access from an external client, then separately assess whether
   SSH can be safely confined to a restricted per-session workspace.
7. Test revocation, expiry, cross-identity isolation, quota enforcement,
   runner cancellation, tunnel teardown, and reconnect behavior.

## Important limits

GitHub-hosted runners are temporary and job execution is time-limited. This design is suitable for on-demand compute sessions, not continuous availability, persistent user data, or a permanent SSH server. The current API queue is only an authenticated front end; until a runner-side executor and public tunnel are deployed, submitted tasks remain queued and cannot be executed. Persist required task outputs
to a separately secured artifact/object-storage mechanism; never rely on the
runner filesystem surviving a job.

## Upstream references

- GitHub Actions runner reference: https://docs.github.com/en/actions/reference/runners/github-hosted-runners
- GitHub Actions usage limits: https://docs.github.com/en/actions/learn-github-actions/usage-limits-billing-and-administration
- Cloudflare Tunnel setup: https://developers.cloudflare.com/tunnel/get-started/
- Tunnel routing and SSH/TCP: https://developers.cloudflare.com/tunnel/concepts/routing/
- SSH with client-side cloudflared: https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/use-cases/ssh/ssh-cloudflared-authentication/
