#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_USER="matrixflow-worker"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Run with sudo: sudo bash worker/install_worker.sh" >&2
  exit 1
fi

if ! id "$SERVICE_USER" >/dev/null 2>&1; then
  useradd --system --home-dir /var/lib/matrixflow-worker --create-home --shell /usr/sbin/nologin "$SERVICE_USER"
fi

install -d -o root -g root -m 0755 /opt/matrixflow
install -m 0755 "$ROOT/worker/matrixflow_worker.py" /opt/matrixflow/matrixflow_worker.py
install -d -o root -g root -m 0755 /etc/matrixflow
if [[ ! -f /etc/matrixflow/worker.env ]]; then
  install -m 0600 "$ROOT/worker/worker.env.example" /etc/matrixflow/worker.env
  echo "Created /etc/matrixflow/worker.env. Edit it before starting the service."
fi
install -m 0644 "$ROOT/worker/systemd/matrixflow-worker.service" /etc/systemd/system/matrixflow-worker.service
systemctl daemon-reload
echo "Installed MatrixFlow worker service."
echo "1. Edit /etc/matrixflow/worker.env with a private HTTPS controller origin and unique worker ID."
echo "2. Start with: systemctl enable --now matrixflow-worker"
echo "3. After first successful enrollment, remove MATRIXFLOW_WORKER_ENROLLMENT_TOKEN from the env file."
echo "4. Check: systemctl status matrixflow-worker"
