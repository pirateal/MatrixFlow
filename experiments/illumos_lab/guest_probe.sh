#!/bin/sh
# MatrixFlow illumos capability inventory. Safe/read-only by default.
# Run as root for the fullest inventory; no host or network configuration is changed.
set -u

OUT="${1:-matrixflow-illumos-probe.txt}"
{
  echo "matrixflow_illumos_probe_version=1"
  echo "timestamp_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ' 2>/dev/null || date)"
  echo "uname=$(uname -a 2>&1)"
  echo "isainfo=$(isainfo -kv 2>&1 || true)"
  echo "release=$(cat /etc/release 2>/dev/null || echo unavailable)"
  echo
  for cmd in psrinfo prtconf svcs svcadm svccfg zpool zfs dtrace zonecfg zoneadm \
             ipadm dladm ipmpstat pooladm poolcfg projadd roles profiles \
             pfexec mdb digest; do
    if command -v "$cmd" >/dev/null 2>&1; then
      printf 'command_%s=available:%s\n' "$cmd" "$(command -v "$cmd")"
    else
      printf 'command_%s=missing\n' "$cmd"
    fi
  done
  echo
  echo "[cpu]"
  psrinfo -pv 2>&1 || true
  echo
  echo "[services]"
  svcs -a 2>&1 | head -100 || true
  echo
  echo "[zfs]"
  zpool list 2>&1 || true
  zfs list 2>&1 || true
  echo
  echo "[dtrace_probe_discovery]"
  dtrace -l -n 'syscall:::entry' 2>&1 | head -60 || true
  echo
  echo "[zones]"
  zoneadm list -cp 2>&1 || true
  echo
  echo "[network_links]"
  dladm show-link 2>&1 || true
  echo
  echo "[network_addresses]"
  ipadm show-addr 2>&1 || true
  echo
  echo "[ipmp]"
  ipmpstat -a 2>&1 || true
  echo
  echo "[resource_pools]"
  pooladm 2>&1 || true
  echo
  echo "[rbac]"
  roles 2>&1 || true
  profiles 2>&1 || true
  echo
  echo "[digest]"
  digest -l 2>&1 || true
} > "$OUT"

echo "Wrote $OUT"
