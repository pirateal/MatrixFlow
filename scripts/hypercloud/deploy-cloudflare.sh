#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CF_DIR="$ROOT/cloudflare/hypercloud"
DB_NAME="matrixflow-hypercloud"

command -v node >/dev/null || { echo "Node.js is required." >&2; exit 1; }
command -v npx >/dev/null || { echo "npm/npx is required." >&2; exit 1; }
[[ -f "$CF_DIR/wrangler.toml" ]] || { echo "Run this from a MatrixFlow checkout." >&2; exit 1; }

echo "MatrixFlow HyperCloud — Cloudflare Free deployment"
echo "This creates/updates Cloudflare resources in the account you authorize."
echo "No custom domain or paid VM is required."
echo
read -r -p "Continue? [y/N] " answer
[[ "$answer" == "y" || "$answer" == "Y" ]] || exit 0

cd "$CF_DIR"
npx --yes wrangler@latest login
npx --yes wrangler@latest whoami

echo
echo "Creating the D1 database and updating wrangler.toml with its ID..."
npx --yes wrangler@latest d1 create "$DB_NAME" --binding DB --update-config --location oc

echo
echo "Applying the checked-in D1 migrations..."
npx --yes wrangler@latest d1 migrations apply "$DB_NAME" --remote

echo
echo "Enter the dedicated GitHub App values. Inputs are not saved in this repository."
read -r -p "GitHub App ID: " app_id
read -r -p "GitHub App installation ID for pirateal/MatrixFlow: " installation_id
read -r -s -p "Provisioning secret (long random value): " provisioning_secret; echo
read -r -s -p "Callback secret (different long random value): " callback_secret; echo
read -r -p "Path to downloaded GitHub App PEM private key: " pem_path

[[ -n "$app_id" && -n "$installation_id" && -n "$provisioning_secret" && -n "$callback_secret" ]] || {
  echo "All IDs and secrets are required." >&2; exit 1;
}
[[ -f "$pem_path" ]] || { echo "PEM file not found: $pem_path" >&2; exit 1; }

printf '%s' "$app_id" | npx --yes wrangler@latest secret put GITHUB_APP_ID
printf '%s' "$installation_id" | npx --yes wrangler@latest secret put GITHUB_INSTALLATION_ID
cat "$pem_path" | npx --yes wrangler@latest secret put GITHUB_APP_PRIVATE_KEY
printf '%s' "$provisioning_secret" | npx --yes wrangler@latest secret put PROVISIONING_SECRET
printf '%s' "$callback_secret" | npx --yes wrangler@latest secret put CALLBACK_SECRET

unset provisioning_secret callback_secret app_id installation_id

echo
echo "Deploying the Worker..."
npx --yes wrangler@latest deploy

echo
echo "Worker deployment completed. Copy the workers.dev URL printed above."
echo "Next: add HYPERCLOUD_GATEWAY_URL and HYPERCLOUD_CALLBACK_SECRET as GitHub Actions repository secrets."
echo "Then run the external x86_64 and aarch64 task qualification before issuing AI tokens."
