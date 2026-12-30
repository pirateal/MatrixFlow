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
REPO_ROOT="$(cd "$ROOT/../.." && pwd)"
install -m 0755 "$ROOT/worker/matrixflow_worker.py" /opt/matrixflow/matrixflow_worker.py
install -m 0644 "$ROOT/worker/mux_client.py" /opt/matrixflow/mux_client.py
install -m 0755 "$ROOT/worker/check_mux_connection.py" /opt/matrixflow/check_mux_connection.py
install -m 0644 "$REPO_ROOT/experiments/network_node/tcp_mux.py" /opt/matrixflow/tcp_mux.py
install -m 0644 "$REPO_ROOT/experiments/cache_circuits/fp4_logic_fabric.c" /opt/matrixflow/fp4_logic_fabric.c
if ! command -v cc >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends build-essential
  fi
fi
if command -v cc >/dev/null 2>&1; then
  cc -O3 -std=c11 -fPIC -shared -DMATRIXFLOW_FP4_LIBRARY -o /opt/matrixflow/libmatrixflow_fp4.so /opt/matrixflow/fp4_logic_fabric.c
  chmod 0755 /opt/matrixflow/libmatrixflow_fp4.so
else
  echo "WARNING: no C compiler found; native FP4 shard jobs will be unavailable on this worker." >&2
fi
install -d -o root -g root -m 0755 /etc/matrixflow
if [[ ! -f /etc/matrixflow/worker.env ]]; then
  install -m 0600 "$ROOT/worker/worker.env.example" /etc/matrixflow/worker.env
  echo "Created /etc/matrixflow/worker.env. Edit it before starting the service."
fi
install -m 0644 "$ROOT/worker/systemd/matrixflow-worker.service" /etc/systemd/system/matrixflow-worker.service
systemctl daemon-reload
echo "Installed MatrixFlow worker service."
echo "1. Edit /etc/matrixflow/worker.env with a private HTTPS controller origin, unique worker ID and Mux endpoint."
echo "2. Start with: systemctl enable --now matrixflow-worker"
echo "3. After first successful enrollment, remove MATRIXFLOW_WORKER_ENROLLMENT_TOKEN from the env file."
echo "4. Install the controller Mux CA at the configured MATRIXFLOW_MUX_CA path."
echo "5. Check: systemctl status matrixflow-worker"
