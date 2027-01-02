#!/usr/bin/env bash
set -euo pipefail

# One-time operator bootstrap for MatrixFlow HyperCloud.
# Requires Node.js/npm, Python 3, OpenSSL, and an authenticated Wrangler session.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT/cloudflare/hypercloud"

command -v npx >/dev/null || { echo "Node.js/npm is required." >&2; exit 1; }
command -v python3 >/dev/null || { echo "Python 3 is required." >&2; exit 1; }
command -v openssl >/dev/null || { echo "OpenSSL is required." >&2; exit 1; }

echo "Checking Cloudflare authentication..."
npx --yes wrangler whoami

DB_NAME="matrixflow-hypercloud"
CONFIG="wrangler.toml"
if grep -q "REPLACE_WITH_CLOUDFLARE_D1_DATABASE_ID" "$CONFIG"; then
  echo "Creating Cloudflare D1 database: $DB_NAME"
  CREATE_OUTPUT="$(npx --yes wrangler d1 create "$DB_NAME" --json)"
  DB_ID="$(printf '%s' "$CREATE_OUTPUT" | python3 -c '
import json,sys
obj=json.load(sys.stdin)
def find(v):
    if isinstance(v,dict):
        for k,x in v.items():
            if k in ("database_id","uuid") and isinstance(x,str) and len(x)>20:
                return x
        for x in v.values():
            got=find(x)
            if got: return got
    elif isinstance(v,list):
        for x in v:
            got=find(x)
            if got: return got
    return None
print(find(obj) or "")
')"
  if [[ -z "$DB_ID" ]]; then
    echo "Could not parse the D1 database ID. Create/read the database in Cloudflare and set database_id in $CONFIG." >&2
    printf '%s\n' "$CREATE_OUTPUT" >&2
    exit 1
  fi
  python3 - "$CONFIG" "$DB_ID" <<'PY'
import pathlib,re,sys
p=pathlib.Path(sys.argv[1]); s=p.read_text()
s,n=re.subn(r'database_id\s*=\s*"[^"]+"', 'database_id = "'+sys.argv[2]+'"', s, count=1)
if n != 1: raise SystemExit("Expected exactly one database_id entry")
p.write_text(s)
PY
fi

echo "Applying D1 schema..."
npx --yes wrangler d1 execute "$DB_NAME" --remote --file migrations/0001_init.sql

read -r -p "GitHub App ID: " APP_ID
read -r -p "GitHub App installation ID: " INSTALL_ID
read -r -p "Path to downloaded GitHub App PEM private key: " KEY_FILE
[[ -s "$KEY_FILE" ]] || { echo "Private key file not found or empty." >&2; exit 1; }

PROVISIONING_SECRET="$(openssl rand -hex 32)"
CALLBACK_SECRET="$(openssl rand -hex 32)"

put_secret() {
  local name="$1" value="$2"
  printf '%s' "$value" | npx --yes wrangler secret put "$name"
}
put_secret GITHUB_APP_ID "$APP_ID"
put_secret GITHUB_INSTALLATION_ID "$INSTALL_ID"
npx --yes wrangler secret put GITHUB_APP_PRIVATE_KEY < "$KEY_FILE"
put_secret PROVISIONING_SECRET "$PROVISIONING_SECRET"
put_secret CALLBACK_SECRET "$CALLBACK_SECRET"

echo "Deploying HyperCloud Worker..."
npx --yes wrangler deploy

echo
echo "BOOTSTRAP COMPLETE — store these values in a password manager now."
echo "PROVISIONING_SECRET=$PROVISIONING_SECRET"
echo "HYPERCLOUD_CALLBACK_SECRET=$CALLBACK_SECRET"
echo
echo "Add HYPERCLOUD_GATEWAY_URL and HYPERCLOUD_CALLBACK_SECRET as GitHub Actions repository secrets."
echo "The gateway URL is the workers.dev URL printed by Wrangler above."
echo "Do not commit or paste either secret into chat."
