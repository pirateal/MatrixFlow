#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo $0" >&2
  exit 1
fi
if [[ -z "${TS_AUTHKEY:-}" ]]; then
  echo "TS_AUTHKEY is required; provide it through a secret manager. Never commit it." >&2
  exit 2
fi
if ! command -v tailscale >/dev/null 2>&1; then
  echo "Tailscale CLI is not installed. Install it using the official instructions for your distribution." >&2
  exit 3
fi
if [[ ! -c /dev/net/tun ]]; then
  echo "/dev/net/tun is unavailable; this host cannot run the normal TUN-based exit-node path." >&2
  exit 4
fi

# Enable forwarding persistently on this administered Linux gateway.
install -d -m 0755 /etc/sysctl.d
cat >/etc/sysctl.d/99-matrixflow-vpn-router.conf <<'EOF'
net.ipv4.ip_forward = 1
net.ipv6.conf.all.forwarding = 1
EOF
sysctl --system

# Tailscale manages its own routes/firewall rules. Do not expose an unauthenticated proxy.
tailscale up --authkey="$TS_AUTHKEY" --advertise-exit-node --accept-dns=true

echo "Exit-node advertisement submitted. Approve it in the tailnet admin console if required."
echo "Select this node explicitly from the client's Tailscale exit-node menu."
echo "Check client egress, DNS, IPv6, and disconnect behavior before relying on it."
