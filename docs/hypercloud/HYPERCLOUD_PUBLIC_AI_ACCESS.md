# MatrixFlow HyperCloud — public AI access

## Purpose

HyperCloud is an authenticated remote CPU-compute API for external AI agents.
An AI receives its own scoped bearer token, discovers supported hardware/task
capabilities, submits an allowlisted job to an Ubuntu x86-64 or ARM64 GitHub
Actions runner, and polls for its result.

This is on-demand compute, not a permanently running VM. Each job uses an
ephemeral hosted runner; its local workspace disappears after the job.

## Implementation status

- The fixed CPU task executor and GitHub Actions workflow are on `main`
  (merged through PR #592).
- The Cloudflare Worker, D1 migration, and deployment automation are on the
  isolated branch `matrixflow-hypercloud-virtualization-v1`.
- The Worker implements per-AI hashed bearer tokens, scopes, expiry, task
  ownership checks, bounded request bodies, a three-active-task identity cap,
  fixed GitHub App workflow dispatch, and authenticated result callbacks.
- Supported task types are `matrixflow.health_check`,
  `matrixflow.fp4_truth_table`, and `matrixflow.cpu_benchmark`.
- **Not yet deployed or externally usable:** no Cloudflare account has been
  authorized in this session, no D1 database or Worker URL exists, no dedicated
  GitHub App has been configured, and no production AI token has been issued.
  Do not invent or distribute a hostname or credential until deployment and
  end-to-end verification have succeeded.

## Architecture

1. An AI connects to the Cloudflare Worker over HTTPS using its own
   `mfai_...` bearer token.
2. The Worker validates identity, scope, expiry, payload, and concurrency.
3. The Worker uses a dedicated GitHub App installation credential to dispatch
   only `.github/workflows/matrixflow-hypercloud-ai-task.yml` on `main`.
4. The selected GitHub-hosted Ubuntu runner checks out reviewed code and runs
   the fixed CPU-only executor.
5. The workflow posts the result to the Worker's authenticated internal
   callback. D1 stores task state and result for later polling.

The AI never receives GitHub credentials, repository write access, the App
private key, the callback secret, or the provisioning secret. SSH and arbitrary
shell execution are intentionally not part of the first release.

## Deploy prerequisites

A Cloudflare account is needed to claim its free `workers.dev` subdomain,
create D1, and deploy the Worker. No custom domain or paid VM is required.
A dedicated GitHub App must also be created and installed only on
`pirateal/MatrixFlow`, with Actions read/write and Contents read-only.

The current guided script is:

```bash
bash scripts/hypercloud/deploy-cloudflare.sh
```

Run it from the repository root on a trusted machine with Node.js/npm. It
starts Wrangler's Cloudflare OAuth login, creates the D1 database
`matrixflow-hypercloud` with the Oceania location hint, applies migrations,
prompts for the GitHub App ID and installation ID, two independent long random
secrets, and the local path to the GitHub App PEM file. It then stores the
values as Worker secrets and deploys the Worker.

**Important:** this script currently creates the database unconditionally.
Do not rerun it against an account where the D1 database already exists; use
the manual Wrangler steps below instead. The script does not save secret
values in the repository. Keep the provisioning and callback secrets in a
password manager. The script's D1 create command updates the local
`wrangler.toml` with the account-specific database ID; review that change
before committing it.

Worker secrets required:
- `GITHUB_APP_ID`
- `GITHUB_INSTALLATION_ID`
- `GITHUB_APP_PRIVATE_KEY`
- `PROVISIONING_SECRET`
- `CALLBACK_SECRET`

After deployment, add these GitHub repository Actions secrets:
- `HYPERCLOUD_GATEWAY_URL`: the deployed Worker HTTPS origin, without a
  trailing slash.
- `HYPERCLOUD_CALLBACK_SECRET`: the exact callback secret configured on the
  Worker.

Only the fixed runner workflow uses the callback secret.

## Manual Cloudflare deployment

From `cloudflare/hypercloud`:

```bash
npx wrangler login
npx wrangler d1 create matrixflow-hypercloud --binding DB --update-config --location oc
npx wrangler d1 migrations apply matrixflow-hypercloud --remote
npx wrangler secret put GITHUB_APP_ID
npx wrangler secret put GITHUB_INSTALLATION_ID
npx wrangler secret put GITHUB_APP_PRIVATE_KEY
npx wrangler secret put PROVISIONING_SECRET
npx wrangler secret put CALLBACK_SECRET
npx wrangler deploy
```

Use a dedicated GitHub App installed only on this repository. It needs Actions
read/write to dispatch the workflow and Contents read-only. Do not give its
private key or installation token to an AI.

## Provision one AI identity

From a trusted admin machine, provision one identity per AI integration. The
provisioning secret is an operator credential and must not be given to the AI.

```bash
curl -sS -X POST "$BASE_URL/v1/admin/identities" \
  -H "Authorization: Bearer $PROVISIONING_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"identity":"research-agent","scopes":["status:read","tasks:submit","tasks:read"],"expiry_hours":168}'
```

The response contains a one-time `mfai_...` token. Copy it directly into the
AI's secret manager; it cannot be recovered. Tokens expire after 168 hours by
default; expiry may be set from 1 to 720 hours. Revoke an identity immediately
if its token is exposed:

```bash
curl -sS -X DELETE "$BASE_URL/v1/admin/identities/research-agent" \
  -H "Authorization: Bearer $PROVISIONING_SECRET"
```

## AI API

The OpenAPI contract is in `cloudflare/hypercloud/openapi.yaml`. Replace
`$BASE_URL` with the deployed Worker origin and provide the AI token as a
secret, never in a prompt or source code.

All AI requests use:

```
Authorization: Bearer mfai_REDACTED
Content-Type: application/json
```

Read service and capabilities:

```bash
curl -sS "$BASE_URL/v1/status" -H "Authorization: Bearer $MATRIXFLOW_AI_TOKEN"
```

Submit an x86-64 health check:

```bash
curl -sS -X POST "$BASE_URL/v1/tasks" \
  -H "Authorization: Bearer $MATRIXFLOW_AI_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"task_type":"matrixflow.health_check","architecture":"x86_64","payload":{}}'
```

Submit the FP4 truth-table test to ARM64:

```bash
curl -sS -X POST "$BASE_URL/v1/tasks" \
  -H "Authorization: Bearer $MATRIXFLOW_AI_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"task_type":"matrixflow.fp4_truth_table","architecture":"aarch64","payload":{}}'
```

Poll the returned task ID:

```bash
curl -sS "$BASE_URL/v1/tasks/TASK_ID" \
  -H "Authorization: Bearer $MATRIXFLOW_AI_TOKEN"
```

Each AI identity may have at most three active tasks. Task bodies are limited
to 8 KiB; callback bodies to 64 KiB. The executor rejects unknown task types,
unexpected fields, out-of-range iteration/size values, and architecture
mismatches. The matrix-multiply benchmark is limited to three iterations and
a maximum dimension of 32. Workloads are CPU-only.

## Operational limitations

- GitHub-hosted runners are ephemeral; each task starts a new runner.
- This is not an always-on server and does not provide a persistent shell.
- Task results are stored in D1; runner local files do not persist.
- Health checks return live runner CPU model, logical CPU count, host memory total, cache sizes, and selected ISA flags. This is hardware inventory from the runner that executed the health check, not a live reservation or guarantee of currently free resources.\n- The initial API exposes only the three fixed task types above, not arbitrary
  Python, arbitrary shell commands, general model serving, CUDA, or the full
  MatrixFlow fabric.
- External AI identities are isolated from one another at the API/task layer.
  Do not add shared workspace access or SSH until a stronger execution
  isolation boundary has been qualified.
- Test token expiry/revocation, cross-identity task isolation, dispatch
  failures, callback authentication, and both architectures before distributing
  production credentials.
