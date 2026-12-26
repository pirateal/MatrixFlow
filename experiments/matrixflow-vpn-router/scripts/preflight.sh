#!/usr/bin/env bash
set -euo pipefail

echo "MatrixFlow VPN Router preflight"
echo "== OS =="
uname -a
if [[ -r /etc/os-release ]]; then . /etc/os-release; echo "${PRETTY_NAME:-unknown}"; fi

echo
echo "== Identity / runtime =="
id
printf 'hostname: '; hostname
printf 'virtualization: '; (systemd-detect-virt 2>/dev/null || true)
printf 'GitHub Actions: %s\n' "${GITHUB_ACTIONS:-false}"
printf 'TUN device: '
if [[ -c /dev/net/tun ]]; then echo available; else echo missing; fi

echo
echo "== Network capabilities =="
if command -v ip >/dev/null 2>&1; then
  ip -brief address || true
  ip route || true
else
  echo "iproute2 not installed"
fi
printf 'IPv4 forwarding: '
if [[ -r /proc/sys/net/ipv4/ip_forward ]]; then cat /proc/sys/net/ipv4/ip_forward; else echo unavailable; fi
printf 'IPv6 forwarding: '
if [[ -r /proc/sys/net/ipv6/conf/all/forwarding ]]; then cat /proc/sys/net/ipv6/conf/all/forwarding; else echo unavailable; fi

echo
echo "== Tools =="
for tool in tailscale tailscaled wg iptables nft curl; do
  if command -v "$tool" >/dev/null 2>&1; then printf '%s: %s\n' "$tool" "$(command -v "$tool")"; else printf '%s: missing\n' "$tool"; fi
done

echo
echo "== Outbound address (informational) =="
if command -v curl >/dev/null 2>&1; then
  curl --max-time 8 -fsS https://api.ipify.org || echo "Unable to query public IPv4"
  echo
else
  echo "curl unavailable; skipped"
fi

echo
echo "Preflight is read-only. It does not enable forwarding or start a VPN."
