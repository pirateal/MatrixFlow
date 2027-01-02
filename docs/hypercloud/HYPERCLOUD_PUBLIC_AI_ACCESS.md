# Hypercloud public AI access — deployment design

Status: design/preflight only. This document does not claim that a public endpoint,
SSH account, Cloudflare Tunnel, DNS record, or persistent host has been deployed.

## Security boundary

Do not expose `experiments/hypercloud/server.py` directly to the public Internet.
In the current implementation, GET routes `/`, `/api/status`, and `/api/vms`
are unauthenticated. VM POST routes use one shared bearer token. That is not a
multi-AI identity or authorization model.

Do not use a GitHub-hosted Actions runner as the public Hypercloud host. Hosted
runners are disposable jobs; the current QEMU TCG qualification is not a
persistent VM service. A persistent Ubuntu x86-64 or ARM64 host is required.

## Target public topology

- `api.<owned-domain>`: public HTTPS hostname routed through a named Cloudflare
  Tunnel to a local-only Hypercloud API gateway.
- `console.<owned-domain>`: operator dashboard protected by Cloudflare Access
  identity policy; never anonymous.
- `ssh.<owned-domain>`: SSH over Cloudflare Tunnel, protected by Cloudflare
  Access and per-AI SSH public keys.
- The origin listens only on loopback/private interfaces. No inbound SSH/API
  firewall ports are opened. The host initiates the tunnel outbound.

Cloudflare Tunnel supports HTTP and SSH/TCP published routes. Non-HTTP clients
need `cloudflared` on the client side. Configure a catch-all deny route and
protect each published hostname with an Access application/policy.

## Identity model

Create one independent identity per AI integration, for example `agent-a` and
`agent-b`. Never share the human administrator account, root, a global SSH
private key, or the existing VM control token.

Each AI identity must have:
- its own API credential, stored hashed at rest and shown only once at creation;
- explicitly assigned scopes and revocation;
- an individual Linux account and SSH public key if shell access is enabled;
- a private workspace, no sudo, no root login, and no access to other AI homes;
- CPU, memory, process-count, storage, and concurrency quotas;
- audit records identifying the AI identity for submitted work.

API and SSH credentials are separate. Rotate/revoke them independently.

## API capability boundary

The AI-facing API should expose a versioned, authenticated capability interface,
not an arbitrary shell endpoint. Initial scopes should be:
- `status:read`
- `nodes:read`
- `services:read`
- `tasks:submit`
- `tasks:read`

Task submission must map only to the existing `HypercloudControlPlane.SERVICE_CATALOG`
and validate payload sizes, task identifiers, requested architecture, and
resource requirements. Do not expose generic command execution, host filesystem
access, worker registration, raw database access, or VM create/stop/restore to
ordinary AI credentials. VM administration remains a separate operator-only
scope and credential.

The gateway must fail closed when the key file is missing, malformed, world
readable, or contains duplicate identities. Use constant-time token hash
comparison, bounded request bodies, per-identity rate/concurrency limits,
request timeouts, and audit logs that never record bearer tokens.

## Host hardening

- Ubuntu LTS, supported updates, non-root service account.
- SSH: public-key only, no root login, no password auth, no agent forwarding,
  no TCP forwarding, no X11 forwarding; allow only the dedicated AI group.
- Use systemd service/slice controls for CPU, memory, tasks, and filesystem
  access. Set explicit disk quotas/workspace limits.
- Bind the gateway and existing dashboard to loopback only.
- Keep secrets in root-owned files with mode 0600 or a secret manager.
- Firewall inbound deny-by-default. Permit only required outbound tunnel,
  package, and MatrixFlow worker connectivity.
- Back up the durable pool database and workspace data. Do not assume a runner
  filesystem survives a runner recycle.
- Test revocation, expired credentials, malformed requests, cross-user file
  isolation, resource exhaustion, and host restart recovery before onboarding.

## Deployment inputs required

The following are not present in the repository and cannot be inferred:
1. A persistent Ubuntu host/VM and a way to administer it (SSH or provider
   console). It must not be a temporary GitHub Actions runner.
2. An owned domain active in Cloudflare DNS, plus the intended public hostname.
3. A Cloudflare Tunnel token or permission to create a tunnel and Access
   applications/policies.
4. The AI client's SSH public key (never its private key) if SSH access is wanted.
5. Per-AI CPU/RAM/storage/concurrency limits.

Do not paste private keys, API tokens, passwords, or Cloudflare tunnel tokens
into GitHub, chat, source files, or issue comments. Enter secrets directly on
the host or in the relevant provider secret manager.

## Rollout sequence

1. Implement and test the scoped AI API gateway and per-identity credential
   manager on the isolated Hypercloud branch.
2. Provision the persistent host and isolated Linux accounts; keep services
   bound to loopback.
3. Create Cloudflare Tunnel routes and Access policies for API, console, and
   SSH. Keep the origin ports closed to inbound Internet traffic.
4. Verify API calls with a service identity and SSH with a dedicated public key.
5. Verify quota enforcement, audit attribution, credential revocation, and
   fail-closed behavior.
6. Only then give the other AI its own hostname, username, public key workflow,
   API key, scopes, and quota summary.

## Upstream references

- Cloudflare Tunnel setup: https://developers.cloudflare.com/tunnel/get-started/
- Tunnel routing and SSH/TCP: https://developers.cloudflare.com/tunnel/concepts/routing/
- SSH with client-side cloudflared: https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/use-cases/ssh/ssh-cloudflared-authentication/
- Cloudflare Tunnel fundamentals: https://developers.cloudflare.com/tunnel/concepts/
