# Deploy MatrixFlow HyperCloud AI access (Cloudflare Free + GitHub Actions)

This is the public API design for AI access. Cloudflare Workers + D1 host the
authenticated HTTPS API and durable task records; a narrowly permissioned
GitHub App dispatches one fixed workflow; GitHub-hosted x86-64 or ARM64 runners
execute reviewed CPU-only MatrixFlow tasks and post results back.

No inbound tunnel or persistent VM is required. A workers.dev hostname is
available after deployment if the Cloudflare account has Workers enabled.

## Current status

- Worker source, D1 schema, and deployment configuration are on the isolated
  branch `matrixflow-hypercloud-virtualization-v1`.
- The fixed CPU executor and `workflow_dispatch` runner integration were merged to `main` in [PR #592](https://github.com/pirateal/MatrixFlow/pull/592) (merge commit `562eb6922b75565cd378d6c5df6730f2017bf7ab`).
- Gateway authentication, runner task validation, Worker syntax, and D1 schema checks passed in GitHub Actions; the latest concurrency-limit test is tracked on this branch.
- The Worker source, D1 schema, and deployment configuration remain on the isolated branch `matrixflow-hypercloud-virtualization-v1`; they have not been merged or deployed.
- **Not deployed:** no Cloudflare Worker/D1, GitHub App, hostname, production secret, AI credential, or live external task execution has been configured.
- The runner workflow is now present on the default branch, satisfying GitHub's `workflow_dispatch` requirement. The public API still needs its Cloudflare and GitHub App configuration.

## Guided bootstrap (recommended)

After creating and installing the dedicated GitHub App described below, run
this from the MatrixFlow repository root on a machine with Node.js, Python 3,
OpenSSL, and Wrangler's Cloudflare login completed:

```sh
bash cloudflare/hypercloud/deploy-free.sh
```

The script checks Wrangler authentication, creates the D1 database if the
configuration still has its placeholder ID, applies the schema, prompts for
the GitHub App IDs and PEM file, generates fresh provisioning/callback secrets,
stores Worker secrets, and deploys the Worker. Give the script an absolute path
to the PEM file. It prints the one-time provisioning secret and callback secret
at the end; save them in a password manager and do not paste them into chat.
It also prints the deployed `workers.dev` URL. Add that URL and the callback
secret to the GitHub repository Actions secrets as described below.

The script updates the local `wrangler.toml` with the D1 database ID. Keep
that non-secret configuration change in the MatrixFlow branch after deployment.
Re-running the script reuses the configured D1 database and refreshes secrets;
do not rerun casually after provisioning AI identities because it rotates the
admin and callback credentials.

## Guided deployment script

After the dedicated GitHub App has been created and installed on
`pirateal/MatrixFlow`, run this from a trusted machine with Node.js/npm:

```bash
bash scripts/hypercloud/deploy-cloudflare.sh
```

The script uses Wrangler's interactive Cloudflare OAuth login, creates the D1
database in the Asia-Pacific region, updates the local Wrangler config with the
database ID, applies the checked-in migrations, prompts for the GitHub App
identifiers and private key path, sets Worker secrets through Wrangler, and
deploys the Worker. It does not write secret values into Git. Review the script
before running it; it creates remote resources in the Cloudflare account you
authorize. If the D1 database already exists, use the manual steps below rather
than blindly rerunning the create step.

## GitHub App (operator setup)

Create a dedicated GitHub App for MatrixFlow HyperCloud. Install it only on
`pirateal/MatrixFlow` and grant the minimum repository permissions:

- Actions: Read and write (required to dispatch the fixed workflow).
- Contents: Read-only (no source writes).

Do not give the AI this App, its private key, or an installation token. Keep the
private key only as a Cloudflare Worker secret. Record the App ID and the
installation ID for the MatrixFlow repository installation.

## Cloudflare Free setup

From the Cloudflare dashboard or Wrangler CLI:

1. Enable Workers and choose a `workers.dev` subdomain.
2. Create a D1 database named `matrixflow-hypercloud`.
3. Put its database ID into `cloudflare/hypercloud/wrangler.toml`.
4. Apply the schema:

   ```sh
   npx wrangler d1 execute matrixflow-hypercloud --remote \
     --file cloudflare/hypercloud/migrations/0001_init.sql
   ```

5. Deploy the Worker from `cloudflare/hypercloud`:

   ```sh
   npx wrangler deploy
   ```

6. Set Worker secrets (Wrangler prompts for values; never put them in Git):

   ```sh
   npx wrangler secret put GITHUB_APP_ID
   npx wrangler secret put GITHUB_INSTALLATION_ID
   npx wrangler secret put GITHUB_APP_PRIVATE_KEY
   npx wrangler secret put PROVISIONING_SECRET
   npx wrangler secret put CALLBACK_SECRET
   ```

Use a long random value for each of the last two secrets. The private key is
the PEM downloaded from the dedicated GitHub App. Keep a secure copy outside
the repository. Do not paste secrets into ChatGPT.

## GitHub Actions secrets

After the Worker has a stable HTTPS `workers.dev` address, add these repository
Actions secrets:

- `HYPERCLOUD_GATEWAY_URL`: the Worker HTTPS origin, without a trailing slash.
- `HYPERCLOUD_CALLBACK_SECRET`: exactly the same random callback secret set
  on the Worker.

Only the fixed runner workflow receives the callback secret. It has
`contents: read`, checks out the reviewed default branch, and runs the
allowlisted CPU executor. The AI never receives a GitHub credential or the
callback secret.

## Create an AI identity

Call the operator-only endpoint once, from a trusted admin machine:

```sh
curl -sS -X POST "https://YOUR-WORKER.workers.dev/v1/admin/identities" \
  -H "Authorization: Bearer YOUR_PROVISIONING_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"identity":"research-agent","scopes":["status:read","tasks:submit","tasks:read"],"expiry_hours":168}'
```

The response contains a one-time `mfai_...` token. Credentials expire after
168 hours by default; set `expiry_hours` between 1 and 720 when provisioning.
Copy the token directly into the AI's secret store. The database stores only its SHA-256 digest. Never put the
token in a prompt, source file, issue, workflow log, or Git commit. Revoke it
immediately if exposed:

```sh
curl -sS -X DELETE "https://YOUR-WORKER.workers.dev/v1/admin/identities/research-agent" \
  -H "Authorization: Bearer YOUR_PROVISIONING_SECRET"
```

## AI API

Base URL: `https://YOUR-WORKER.workers.dev`

Every request uses:

```
Authorization: Bearer mfai_REDACTED
Content-Type: application/json
```

Check service and capabilities:

```sh
curl -sS "$BASE_URL/v1/status" -H "Authorization: Bearer $MATRIXFLOW_AI_TOKEN"
```

Submit a fixed CPU health check:

```sh
curl -sS -X POST "$BASE_URL/v1/tasks" \
  -H "Authorization: Bearer $MATRIXFLOW_AI_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"task_type":"matrixflow.health_check","architecture":"x86_64","payload":{}}'
```

Submit an exhaustive FP4 Boolean truth-table qualification:

```sh
curl -sS -X POST "$BASE_URL/v1/tasks" \
  -H "Authorization: Bearer $MATRIXFLOW_AI_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"task_type":"matrixflow.fp4_truth_table","architecture":"aarch64","payload":{}}'
```

Poll a task:

```sh
curl -sS "$BASE_URL/v1/tasks/TASK_ID" \
  -H "Authorization: Bearer $MATRIXFLOW_AI_TOKEN"
```

Allowed task types are `matrixflow.health_check`,
`matrixflow.fp4_truth_table`, and `matrixflow.cpu_benchmark`. Benchmark
payloads allow only `benchmark`, `iterations`, and `size`; supported
benchmarks are `fp4_truth_table` and `matrix_multiply`. Requests are bounded
and each AI identity may have at most three active tasks.

## Important constraints

- This is remote job execution, not a persistent SSH server. SSH remains
  disabled; no host shell, sudo, Docker socket, or arbitrary command API exists.
- Each task gets a fresh hosted runner. Its workspace disappears at job end.
- The first release runs small fixed CPU workloads only. It does not yet expose
  the complete MatrixFlow fabric, arbitrary model inference, CUDA, or a
  persistent filesystem.
- The worker dispatches only the fixed workflow using a dedicated GitHub App.
  Never grant the AI the App credential or Actions write permission.
- Configure repository and Cloudflare account billing/usage alerts. Stay within
  free-tier quotas; reject requests that exceed concurrency and task limits.
- Before handing the endpoint to an external AI, test authentication,
  cross-identity isolation, revocation, dispatch failure, result callbacks,
  and a full x86-64 and ARM64 task from outside the admin environment.
