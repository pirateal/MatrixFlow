#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="/etc/matrixflow/service-desktop.env"
MUX_DIR="$ROOT/experiments/service_desktop/secrets/mux"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Run with sudo: sudo bash deployments/controller/install_controller.sh" >&2
  exit 1
fi
if [[ "$ROOT" != "/opt/MatrixFlow" ]]; then
  echo "Clone MatrixFlow to /opt/MatrixFlow before installing. Current path: $ROOT" >&2
  exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  echo "Docker Engine with the Docker Compose v2 plugin is required." >&2
  echo "Install Docker first, then rerun this installer." >&2
  exit 1
fi
for command in openssl sed grep install; do
  command -v "$command" >/dev/null 2>&1 || { echo "Missing required command: $command" >&2; exit 1; }
done

install -d -o root -g root -m 0700 /etc/matrixflow
install -d -o root -g root -m 0750 /srv/matrixflow/data /srv/matrixflow/backups
install -d -o root -g root -m 0700 "$MUX_DIR"

if [[ ! -f "$ENV_FILE" ]]; then
  install -m 0600 "$ROOT/experiments/service_desktop/.env.example" "$ENV_FILE"
  DB_PASSWORD="$(openssl rand -hex 32)"
  ADMIN_PASSWORD="$(openssl rand -hex 32)"
  SESSION_SECRET="$(openssl rand -hex 48)"
  ENROLLMENT_TOKEN="$(openssl rand -hex 32)"
  sed -i "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$DB_PASSWORD|" "$ENV_FILE"
  sed -i "s|^DATABASE_URL=.*|DATABASE_URL=postgresql+psycopg://matrixflow:$DB_PASSWORD@db:5432/matrixflow|" "$ENV_FILE"
  sed -i "s|^MATRIXFLOW_ADMIN_PASSWORD=.*|MATRIXFLOW_ADMIN_PASSWORD=$ADMIN_PASSWORD|" "$ENV_FILE"
  sed -i "s|^MATRIXFLOW_SESSION_SECRET=.*|MATRIXFLOW_SESSION_SECRET=$SESSION_SECRET|" "$ENV_FILE"
  sed -i "s|^MATRIXFLOW_WORKER_ENROLLMENT_TOKEN=.*|MATRIXFLOW_WORKER_ENROLLMENT_TOKEN=$ENROLLMENT_TOKEN|" "$ENV_FILE"
  echo "Created fresh database, operator, session and worker-enrollment secrets."
fi

set_env() {
  local key="$1" value="$2"
  if grep -q "^$key=" "$ENV_FILE"; then
    sed -i "s|^$key=.*|$key=$value|" "$ENV_FILE"
  else
    printf '%s=%s\n' "$key" "$value" >> "$ENV_FILE"
  fi
}
set_env MATRIXFLOW_COOKIE_SECURE true
set_env MATRIXFLOW_DATA_DIR /srv/matrixflow/data
set_env MATRIXFLOW_MUX_ENABLED true
set_env MATRIXFLOW_MUX_BIND 0.0.0.0
set_env MATRIXFLOW_MUX_PORT 9445
set_env MATRIXFLOW_MUX_CERT_DIR "$MUX_DIR"
set_env MATRIXFLOW_MUX_HOST_BIND 127.0.0.1
set_env MATRIXFLOW_MUX_HOST_PORT 9445

if grep -Eq 'replace-with-|YOUR_PASSWORD|CHANGE_ME' "$ENV_FILE"; then
  echo "Replace every placeholder in $ENV_FILE before starting the controller." >&2
  exit 1
fi
chmod 0600 "$ENV_FILE"

if [[ ! -s "$MUX_DIR/server.key" || ! -s "$MUX_DIR/server.crt" ]]; then
  rm -f "$MUX_DIR/server.key" "$MUX_DIR/server.crt"
  openssl req -x509 -newkey rsa:3072 -sha256 -nodes -days 825 \
    -keyout "$MUX_DIR/server.key" \
    -out "$MUX_DIR/server.crt" \
    -subj "/CN=matrixflow-controller" \
    -addext "subjectAltName=DNS:matrixflow-controller" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,digitalSignature,keyCertSign,keyEncipherment"
  chmod 0600 "$MUX_DIR/server.key"
  chmod 0644 "$MUX_DIR/server.crt"
fi
openssl verify -CAfile "$MUX_DIR/server.crt" "$MUX_DIR/server.crt" >/dev/null
openssl x509 -in "$MUX_DIR/server.crt" -noout -checkhost matrixflow-controller >/dev/null

# Validate the fully substituted Compose environment before systemd is installed.
docker compose --env-file "$ENV_FILE" -f "$ROOT/experiments/service_desktop/docker-compose.yml" config --quiet

install -m 0644 "$ROOT/deployments/controller/matrixflow-service-desktop.service" /etc/systemd/system/matrixflow-service-desktop.service
install -m 0750 "$ROOT/deployments/controller/backup-postgres.sh" /usr/local/sbin/matrixflow-backup-postgres
install -m 0644 "$ROOT/deployments/controller/matrixflow-backup.service" /etc/systemd/system/matrixflow-backup.service
install -m 0644 "$ROOT/deployments/controller/matrixflow-backup.timer" /etc/systemd/system/matrixflow-backup.timer
install -m 0644 "$ROOT/deployments/controller/matrixflow-pinggy-tunnel.service" /etc/systemd/system/matrixflow-pinggy-tunnel.service
install -m 0750 "$ROOT/deployments/controller/prepare-pinggy-tunnel.sh" /usr/local/sbin/matrixflow-prepare-pinggy-tunnel
if [[ ! -f /etc/matrixflow/pinggy.env ]]; then
  install -m 0600 "$ROOT/deployments/controller/pinggy.env.example" /etc/matrixflow/pinggy.env
  echo "Created /etc/matrixflow/pinggy.env. Configure a reserved Pinggy TCP endpoint before enabling the tunnel."
fi
systemctl daemon-reload

echo
echo "MatrixFlow persistent controller installed."
echo "1. Start the private controller: sudo systemctl enable --now matrixflow-service-desktop"
echo "2. Open the desktop locally at http://127.0.0.1:8080 (not public)."
echo "3. Copy the public CA certificate to each enrolled worker:"
echo "   $MUX_DIR/server.crt"
echo "4. For a persistent remote worker endpoint, configure Pinggy Pro:"
echo "   sudo nano /etc/matrixflow/pinggy.env"
echo "   sudo matrixflow-prepare-pinggy-tunnel"
echo "   sudo systemctl enable --now matrixflow-pinggy-tunnel"
echo "5. Enable daily database backups:"
echo "   sudo systemctl enable --now matrixflow-backup.timer"
echo
echo "The public relay forwards only TCP 9445. Never publish the controller API (8000) or desktop (8080) through Pinggy."
