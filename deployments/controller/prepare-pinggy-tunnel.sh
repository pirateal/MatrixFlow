#!/usr/bin/env bash
set -euo pipefail
ENV_FILE="/etc/matrixflow/pinggy.env"
CONFIG="/etc/matrixflow/pinggy_ssh_config"
KNOWN_HOSTS="/etc/matrixflow/pinggy_known_hosts"
EXPECTED_FINGERPRINT="SHA256:nFd5rfJMGuZXvfeRzJ/BtT3TfksAxTWMajcrHRcI7AM"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Run with sudo: sudo matrixflow-prepare-pinggy-tunnel" >&2
  exit 1
fi
if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE. Re-run the MatrixFlow controller installer." >&2
  exit 1
fi
# The configuration is root-owned and mode 0600; source it only as root.
set -a
. "$ENV_FILE"
set +a
: "${PINGGY_TOKEN:?Set PINGGY_TOKEN in $ENV_FILE}"
: "${PINGGY_SSH_HOST:=pro.pinggy.io}"
: "${PINGGY_REMOTE_PORT:?Set the reserved Pinggy TCP remote port}"
: "${PINGGY_PUBLIC_HOST:?Set the public TCP host shown by Pinggy}"
: "${PINGGY_PUBLIC_PORT:?Set the public TCP port shown by Pinggy}"
if [[ ! "$PINGGY_TOKEN" =~ ^[A-Za-z0-9._-]{8,160}$ ]]; then
  echo "PINGGY_TOKEN has an invalid format." >&2
  exit 1
fi
for value in "$PINGGY_REMOTE_PORT" "$PINGGY_PUBLIC_PORT"; do
  if [[ ! "$value" =~ ^[0-9]{1,5}$ ]] || (( value < 1 || value > 65535 )); then
    echo "Pinggy TCP ports must be integers from 1 to 65535." >&2
    exit 1
  fi
done
if [[ "$PINGGY_SSH_HOST" != "pro.pinggy.io" ]]; then
  echo "Only the documented Pinggy Pro SSH gateway pro.pinggy.io is supported by this installer." >&2
  exit 1
fi
if [[ "$PINGGY_PUBLIC_HOST" == *[!A-Za-z0-9.-]* ]]; then
  echo "PINGGY_PUBLIC_HOST must be a DNS hostname." >&2
  exit 1
fi

install -d -o root -g root -m 0700 /etc/matrixflow /root/.ssh /run/matrixflow
if [[ ! -s /root/.ssh/matrixflow_pinggy_ed25519 ]]; then
  ssh-keygen -q -t ed25519 -N "" -C "matrixflow-pinggy-controller" -f /root/.ssh/matrixflow_pinggy_ed25519
  chmod 0600 /root/.ssh/matrixflow_pinggy_ed25519
  chmod 0644 /root/.ssh/matrixflow_pinggy_ed25519.pub
  echo "A dedicated Pinggy SSH key was generated. Register this public key with Pinggy:"
  cat /root/.ssh/matrixflow_pinggy_ed25519.pub
  echo "Then rerun this command to configure the pinned SSH tunnel."
  exit 2
fi

TEMP_KEYS="$(mktemp)"
trap 'rm -f "$TEMP_KEYS"' EXIT
ssh-keyscan -p 443 -t rsa "$PINGGY_SSH_HOST" > "$TEMP_KEYS" 2>/dev/null
if [[ ! -s "$TEMP_KEYS" ]]; then
  echo "Could not retrieve Pinggy SSH host key." >&2
  exit 1
fi
ACTUAL_FINGERPRINT="$(ssh-keygen -lf "$TEMP_KEYS" -E sha256 | awk 'NR == 1 {print $2}')"
if [[ "$ACTUAL_FINGERPRINT" != "$EXPECTED_FINGERPRINT" ]]; then
  echo "Pinggy SSH host key fingerprint mismatch; refusing the tunnel." >&2
  echo "Expected: $EXPECTED_FINGERPRINT" >&2
  echo "Received: $ACTUAL_FINGERPRINT" >&2
  exit 1
fi
install -o root -g root -m 0600 "$TEMP_KEYS" "$KNOWN_HOSTS"

TEMP_CONFIG="$(mktemp)"
cat > "$TEMP_CONFIG" <<EOF
Host matrixflow-pinggy
  HostName $PINGGY_SSH_HOST
  User ${PINGGY_TOKEN}+tcp
  Port 443
  IdentityFile /root/.ssh/matrixflow_pinggy_ed25519
  IdentitiesOnly yes
  BatchMode yes
  StrictHostKeyChecking yes
  UserKnownHostsFile $KNOWN_HOSTS
  HostKeyAlgorithms rsa-sha2-512,rsa-sha2-256,ssh-rsa
  ServerAliveInterval 60
  ServerAliveCountMax 3
  ExitOnForwardFailure yes
  RequestTTY no
  RemoteForward $PINGGY_REMOTE_PORT 127.0.0.1:9445
EOF
install -o root -g root -m 0600 "$TEMP_CONFIG" "$CONFIG"
rm -f "$TEMP_CONFIG"

cat > /run/matrixflow/pinggy-endpoint.env <<EOF
MATRIXFLOW_MUX_CONTROLLER=$PINGGY_PUBLIC_HOST
MATRIXFLOW_MUX_PORT=$PINGGY_PUBLIC_PORT
MATRIXFLOW_MUX_SERVER_NAME=matrixflow-controller
EOF
chmod 0600 /run/matrixflow/pinggy-endpoint.env
echo "PINGGY_TUNNEL_CONFIGURED $PINGGY_PUBLIC_HOST:$PINGGY_PUBLIC_PORT"
echo "The controller Mux port is loopback-only on 127.0.0.1:9445; only that port is reverse-forwarded."
