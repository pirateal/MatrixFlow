#!/usr/bin/env bash
# Provision an Ubuntu 24.04 VM as a MatrixFlow browser desktop.
# Run ON YOUR OWN VM or an authorized cloud VM. Never run this on GitHub-hosted Actions.
set -Eeuo pipefail

if [[ ${EUID} -ne 0 ]]; then
  echo "Run with sudo: sudo -E bash $0" >&2
  exit 1
fi

: "${CLOUDFLARE_TUNNEL_TOKEN:?Set CLOUDFLARE_TUNNEL_TOKEN from your Cloudflare dashboard}"
: "${MATRIXFLOW_VNC_PASSWORD:?Set MATRIXFLOW_VNC_PASSWORD to a unique password (8+ chars)}"
if [[ ${#MATRIXFLOW_VNC_PASSWORD} -lt 8 ]]; then
  echo "MATRIXFLOW_VNC_PASSWORD must be at least 8 characters." >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  xfce4 xfce4-terminal thunar mousepad dbus-x11 \
  xvfb x11vnc novnc websockify nginx curl ca-certificates

id matrixflow >/dev/null 2>&1 || useradd --create-home --shell /bin/bash matrixflow
install -d -o matrixflow -g matrixflow /home/matrixflow
install -d -m 0700 /etc/matrixflow
printf '%s\n' "$MATRIXFLOW_VNC_PASSWORD" | x11vnc -storepasswd /dev/stdin /etc/matrixflow/vnc.pass
chmod 0600 /etc/matrixflow/vnc.pass

# Install Cloudflare's connector. The tunnel's public hostname and Access policy
# are configured in the Cloudflare Zero Trust dashboard, not in this script.
curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb -o /tmp/cloudflared.deb
dpkg -i /tmp/cloudflared.deb
cloudflared service install "$CLOUDFLARE_TUNNEL_TOKEN"

cat >/etc/systemd/system/matrixflow-xvfb.service <<'UNIT'
[Unit]
Description=MatrixFlow virtual X display
After=network.target
[Service]
Type=simple
User=matrixflow
Environment=DISPLAY=:99
ExecStart=/usr/bin/Xvfb :99 -screen 0 1600x900x24 -nolisten tcp
Restart=on-failure
RestartSec=3
[Install]
WantedBy=multi-user.target
UNIT

cat >/etc/systemd/system/matrixflow-xfce.service <<'UNIT'
[Unit]
Description=MatrixFlow XFCE desktop session
After=matrixflow-xvfb.service
Requires=matrixflow-xvfb.service
[Service]
Type=simple
User=matrixflow
Environment=DISPLAY=:99
WorkingDirectory=/home/matrixflow
ExecStart=/usr/bin/dbus-run-session -- /usr/bin/startxfce4
Restart=on-failure
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT

cat >/etc/systemd/system/matrixflow-vnc.service <<'UNIT'
[Unit]
Description=MatrixFlow localhost-only VNC server
After=matrixflow-xfce.service
Requires=matrixflow-xfce.service
[Service]
Type=simple
User=matrixflow
Environment=DISPLAY=:99
ExecStart=/usr/bin/x11vnc -display :99 -localhost -forever -shared -rfbauth /etc/matrixflow/vnc.pass -rfbport 5900
Restart=on-failure
RestartSec=3
[Install]
WantedBy=multi-user.target
UNIT
# Permit the matrixflow account to read the VNC credential without exposing it.
chown root:matrixflow /etc/matrixflow/vnc.pass
chmod 0640 /etc/matrixflow/vnc.pass

cat >/etc/systemd/system/matrixflow-websockify.service <<'UNIT'
[Unit]
Description=MatrixFlow noVNC websocket bridge
After=matrixflow-vnc.service
Requires=matrixflow-vnc.service
[Service]
Type=simple
User=matrixflow
ExecStart=/usr/bin/websockify --web=/usr/share/novnc/ 127.0.0.1:6080 127.0.0.1:5900
Restart=on-failure
RestartSec=3
[Install]
WantedBy=multi-user.target
UNIT

cat >/etc/nginx/sites-available/matrixflow-desktop <<'NGINX'
server {
    listen 127.0.0.1:8080;
    server_name _;
    location = /health {
        add_header Content-Type text/plain;
        return 200 "matrixflow-desktop-ok\n";
    }
    location / {
        proxy_pass http://127.0.0.1:6080;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 3600s;
    }
}
NGINX
rm -f /etc/nginx/sites-enabled/default
ln -sfn /etc/nginx/sites-available/matrixflow-desktop /etc/nginx/sites-enabled/matrixflow-desktop
nginx -t

systemctl daemon-reload
systemctl enable --now matrixflow-xvfb matrixflow-xfce matrixflow-vnc matrixflow-websockify nginx
systemctl restart cloudflared

echo
echo "MatrixFlow desktop services installed."
echo "Next: configure a Cloudflare public hostname -> http://localhost:8080"
echo "Then protect that hostname with a Cloudflare Access application and allow only your identity."
echo "Connect using the hostname; noVNC will request the VNC password you supplied."
echo "Health check: curl http://127.0.0.1:8080/health"
