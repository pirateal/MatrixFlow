#!/usr/bin/env bash
# Read-only preflight for a trusted remote MatrixFlow Native KVM lab host.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VMM_BIN="${MF_VMM_BIN:-$ROOT/experiments/hypercloud/native_vmm/build/mf-vmm}"
fail=0
report() { printf '%-24s %s\n' "$1" "$2"; }
check() {
  local label="$1" value="$2" required="$3"
  report "$label" "$value"
  if [[ "$required" == yes && "$value" != PASS* ]]; then fail=1; fi
}

arch="$(uname -m)"
report "architecture" "$arch"
case "$arch" in x86_64|aarch64) ;; *) check "supported architecture" "FAIL (unsupported)" yes ;; esac

if [[ -e /dev/kvm ]]; then
  if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    check "/dev/kvm access" "PASS (read/write)" yes
  else
    check "/dev/kvm access" "FAIL (not readable and writable by this user)" yes
  fi
else
  check "/dev/kvm device" "FAIL (missing)" yes
fi

if [[ -r /proc/cpuinfo ]]; then
  if grep -Eqi '(^|[[:space:]])(vmx|svm)([[:space:]]|$)' /proc/cpuinfo; then
    report "hardware virtualization" "PASS (vmx/svm flag exposed)"
  elif [[ "$arch" == aarch64 ]]; then
    report "hardware virtualization" "INFO (AArch64 KVM capability is kernel/device mediated)"
  else
    report "hardware virtualization" "WARN (no vmx/svm flag visible)"
  fi
fi

if [[ -x "$VMM_BIN" ]]; then
  probe="$("$VMM_BIN" --probe 2>&1 || true)"
  report "MatrixFlow VMM probe" "$probe"
  if ! grep -q '"usable":true' <<<"$probe"; then fail=1; fi
else
  check "MatrixFlow VMM binary" "FAIL (not built: $VMM_BIN)" yes
fi

for cmd in ip awk grep; do
  if command -v "$cmd" >/dev/null 2>&1; then report "tool:$cmd" "PASS"; else check "tool:$cmd" "FAIL (missing)" yes; fi
done

if command -v ip >/dev/null 2>&1; then
  report "network links" "$(ip -brief link 2>&1 | tr '\n' ';' | cut -c1-500)"
  report "IPv4 addresses" "$(ip -brief -4 address 2>&1 | tr '\n' ';' | cut -c1-500)"
fi

if getent group kvm >/dev/null 2>&1; then
  report "kvm group" "present"
else
  report "kvm group" "not present (device ACL may still grant access)"
fi

if [[ "$fail" -eq 0 ]]; then
  echo "MATRIXFLOW_NATIVE_KVM_LAB_PREFLIGHT_PASS"
else
  echo "MATRIXFLOW_NATIVE_KVM_LAB_PREFLIGHT_FAIL"
  exit 1
fi
