#!/usr/bin/env bash
set -Eeuo pipefail

# HyperCloud host capacity and accelerator probe. Uses only the runner's
# advertised resources; it does not attempt privilege escalation or change
# host settings. QEMU is launched with an inert, paused machine and is killed
# after its startup window.

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) QEMU="qemu-system-x86_64"; MACHINE="q35"; CPU="max" ;;
  aarch64|arm64) QEMU="qemu-system-aarch64"; MACHINE="virt"; CPU="max" ;;
  *) echo "Unsupported host architecture: $ARCH" >&2; exit 2 ;;
esac

THREADS="$(nproc)"
MEM_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo)"
MEM_MB="$((MEM_KB / 1024))"
# Leave 30% for the runner OS, Actions agent, package cache and test harness.
GUEST_MEM_MB="$((MEM_MB * 70 / 100))"
(( GUEST_MEM_MB < 256 )) && GUEST_MEM_MB=256

echo "=== HyperCloud host capacity ==="
printf 'architecture=%s\nlogical_threads=%s\nhost_memory_mb=%s\nvm_memory_budget_mb=%s\n' "$ARCH" "$THREADS" "$MEM_MB" "$GUEST_MEM_MB"
echo "cpu_model:"
awk -F: '/model name|Hardware|Processor/ {gsub(/^[ \t]+/, "", $2); print $2; exit}' /proc/cpuinfo || true
echo "cpu_flags:"
grep -m1 -E '^(flags|Features)[[:space:]]*:' /proc/cpuinfo | cut -c1-240 || true
echo "memory:"
free -h
echo "disk:"
df -h "$RUNNER_TEMP" 2>/dev/null || df -h .

echo "=== KVM availability ==="
if [[ -e /dev/kvm ]]; then
  ls -l /dev/kvm
  if [[ -c /dev/kvm && -r /dev/kvm && -w /dev/kvm ]]; then
    echo "kvm_device_accessible=true"
    KVM_OK=1
  else
    echo "kvm_device_accessible=false"
    KVM_OK=0
  fi
else
  echo "kvm_device_present=false"
  KVM_OK=0
fi
if grep -qwE 'vmx|svm' /proc/cpuinfo; then
  echo "x86_virtualization_flag_present=true"
else
  echo "x86_virtualization_flag_present=false_or_not_applicable"
fi

echo "=== QEMU full-host TCG startup ==="
command -v "$QEMU"
"$QEMU" --version | head -n1
run_probe() {
  local label="$1"; shift
  local log="$RUNNER_TEMP/hypercloud-${label}.log"
  set +e
  timeout --signal=TERM --kill-after=2s 8s "$@" >"$log" 2>&1
  local rc=$?
  set -e
  cat "$log"
  # 124/137 means QEMU stayed alive for the complete startup observation
  # window and was then stopped by timeout.
  if [[ "$rc" -eq 124 || "$rc" -eq 137 ]]; then
    echo "${label}_startup=passed"
  else
    echo "${label}_startup=failed exit_code=$rc"
    return 1
  fi
}

COMMON=(-nodefaults -machine "$MACHINE" -m "${GUEST_MEM_MB}M" -mem-prealloc -smp "$THREADS" -display none -serial none -monitor none -S -no-reboot)
run_probe tcg "$QEMU" "${COMMON[@]}" -accel tcg,thread=multi -cpu "$CPU"

echo "=== KVM full-host startup ==="
if [[ "$KVM_OK" -eq 1 ]]; then
  # KVM is tested only when the device is already accessible to this user.
  run_probe kvm "$QEMU" -nodefaults -machine "$MACHINE,accel=kvm" -cpu host -m "${GUEST_MEM_MB}M" -mem-prealloc -smp "$THREADS" -display none -serial none -monitor none -S -no-reboot
else
  echo "kvm_startup=skipped_unavailable"
fi

echo "=== Capacity probe complete ==="
