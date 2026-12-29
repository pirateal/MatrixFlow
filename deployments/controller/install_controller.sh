#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Run with sudo: sudo bash deployments/controller/install_controller.sh" >&2
  exit 1
fi
if [[ "$ROOT" != "/opt/MatrixFlow" ]]; then
  echo "Clone MatrixFlow to /opt/MatrixFlow before installing this unit. Current path: $ROOT" >&2
  exit 1
fi

install -d -o root -g root -m 0700 /etc/matrixflow
install -d -o root -g root -m 0750 /srv/matrixflow/data /srv/matrixflow/backups\ninstall -d -o root -g root -m 0700 /opt/MatrixFlow/experiments/service_desktop/secrets/mux
if [[ ! -f /etc/matrixflow/service-desktop.env ]]; then
  install -m 0600 "$ROOT/experiments/service_desktop/.env.example" /etc/matrixflow/service-desktop.env
  sed -i 's|^MATRIXFLOW_DATA_DIR=.*|MATRIXFLOW_DATA_DIR=/srv/matrixflow/data|' /etc/matrixflow/service-desktop.env
  sed -i 's|^MATRIXFLOW_COOKIE_SECURE=false$|MATRIXFLOW_COOKIE_SECURE=true|' /etc/matrixflow/service-desktop.env
  echo "Created /etc/matrixflow/service-desktop.env. Replace every placeholder before starting."
fi
install -m 0644 "$ROOT/deployments/controller/matrixflow-service-desktop.service" /etc/systemd/system/matrixflow-service-desktop.service
install -m 0750 "$ROOT/deployments/controller/backup-postgres.sh" /usr/local/sbin/matrixflow-backup-postgres
install -m 0644 "$ROOT/deployments/controller/matrixflow-backup.service" /etc/systemd/system/matrixflow-backup.service
install -m 0644 "$ROOT/deployments/controller/matrixflow-backup.timer" /etc/systemd/system/matrixflow-backup.timer
systemctl daemon-reload
echo "Controller units installed."
echo "Edit /etc/matrixflow/service-desktop.env, then run:"
echo "  systemctl enable --now matrixflow-service-desktop"
echo "  systemctl enable --now matrixflow-backup.timer"
