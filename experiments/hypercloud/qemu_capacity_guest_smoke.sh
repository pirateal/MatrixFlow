#!/usr/bin/env bash
# Boot a real same-architecture Linux guest with the runner's available CPU/RAM.
# KVM is attempted as root only when /dev/kvm exists; TCG is always the fallback.
set -Eeuo pipefail
ARCH="${1:-}"
WORK="${2:-$(mktemp -d)}"
KEEP_WORK_DIR="${KEEP_WORK_DIR:-0}"
CPUS="$(nproc)"
HOST_MEM_MB="$(awk '/MemTotal:/ {print int($2/1024)}' /proc/meminfo)"
GUEST_MEM_MB="$((HOST_MEM_MB * 70 / 100))"
(( GUEST_MEM_MB > 11264 )) && GUEST_MEM_MB=11264
(( GUEST_MEM_MB < 256 )) && GUEST_MEM_MB=256
case "$ARCH" in
  x86_64) QEMU=qemu-system-x86_64; MACHINE=q35; CONSOLE=ttyS0 ;;
  aarch64) QEMU=qemu-system-aarch64; MACHINE=virt; CONSOLE=ttyAMA0 ;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 2 ;;
esac
[[ "$ARCH" == "$(uname -m)" ]] || { echo "Refusing cross-architecture guest"; exit 3; }
for tool in "$QEMU" busybox cpio gzip timeout; do command -v "$tool" >/dev/null || { echo "Missing $tool"; exit 4; }; done
mkdir -p "$WORK/rootfs"/{bin,dev,proc,sys}
ROOT="$WORK/rootfs"
KERNEL="$(find /boot -maxdepth 1 -type f -name 'vmlinuz-*' -print 2>/dev/null | sort | tail -n1)"
[[ -n "$KERNEL" ]] || { echo "No host kernel found"; exit 5; }
install -m 0755 "$(command -v busybox)" "$ROOT/bin/busybox"
for app in sh mount uname sleep cat head poweroff; do ln -sf busybox "$ROOT/bin/$app"; done
sudo mknod -m 600 "$ROOT/dev/console" c 5 1
sudo mknod -m 666 "$ROOT/dev/null" c 1 3
cat > "$ROOT/init" <<'INIT'
#!/bin/sh
export PATH=/bin
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mount -t proc proc /proc
mount -t sysfs sysfs /sys
echo "HYPERCLOUD_GUEST_BOOT_OK"
echo "GUEST_ARCH=$(uname -m)"
echo "GUEST_KERNEL=$(uname -r)"
echo "GUEST_CPUINFO_BEGIN"
cat /proc/cpuinfo
echo "GUEST_MEMINFO_BEGIN"
head -n 5 /proc/meminfo
echo "GUEST_LOAD_BEGIN"
# Short bounded CPU work to verify guest vCPUs execute instructions.
i=0
while [ "$i" -lt 4 ]; do
  (n=0; while [ "$n" -lt 1500000 ]; do n=$((n+1)); done) &
  i=$((i+1))
done
wait
echo "HYPERCLOUD_GUEST_WORKLOAD_DONE"
poweroff -f
INIT
chmod 0755 "$ROOT/init"
sudo chown -R root:root "$ROOT"
(cd "$ROOT"; find . -print0 | cpio --null -o --format=newc 2>/dev/null | gzip -1) > "$WORK/initramfs.gz"
sudo cp "$KERNEL" "$WORK/kernel"
sudo chown "$(id -u):$(id -g)" "$WORK/kernel"
chmod 0644 "$WORK/kernel"
echo "host_arch=$ARCH host_threads=$CPUS host_memory_mb=$HOST_MEM_MB guest_vcpus=$CPUS guest_memory_mb=$GUEST_MEM_MB"
echo "=== TCG guest boot with full allocated capacity ==="
ARGS=(-nodefaults -machine "$MACHINE" -accel tcg,thread=multi -cpu max -m "${GUEST_MEM_MB}M" -smp "$CPUS" -kernel "$WORK/kernel" -initrd "$WORK/initramfs.gz" -append "console=$CONSOLE rdinit=/init panic=-1" -display none -serial stdio -monitor none -no-reboot)
set +e
timeout --signal=TERM --kill-after=5s 120s "$QEMU" "${ARGS[@]}" 2>&1 | tee "$WORK/tcg-guest.log"
RC=${PIPESTATUS[0]}
set -e
if [[ "$RC" -ne 0 ]] || ! grep -q HYPERCLOUD_GUEST_WORKLOAD_DONE "$WORK/tcg-guest.log"; then
  echo "TCG guest boot/workload failed rc=$RC"; exit 6
fi
echo "HYPERCLOUD_TCG_FULL_CAPACITY_PASS"
echo "=== KVM guest boot attempt ==="
if [[ -c /dev/kvm ]]; then
  set +e
  sudo timeout --signal=TERM --kill-after=5s 45s "$QEMU" -nodefaults -machine "$MACHINE,accel=kvm" -cpu host -m "${GUEST_MEM_MB}M" -smp "$CPUS" -kernel "$WORK/kernel" -initrd "$WORK/initramfs.gz" -append "console=$CONSOLE rdinit=/init panic=-1" -display none -serial stdio -monitor none -no-reboot >"$WORK/kvm-guest.log" 2>&1
  KRC=$?
  set -e
  cat "$WORK/kvm-guest.log"
  if [[ "$KRC" -eq 0 ]] && grep -q HYPERCLOUD_GUEST_WORKLOAD_DONE "$WORK/kvm-guest.log"; then
    echo "HYPERCLOUD_KVM_FULL_CAPACITY_PASS"
  else
    echo "HYPERCLOUD_KVM_UNAVAILABLE_OR_FAILED rc=$KRC"
  fi
else
  echo "HYPERCLOUD_KVM_UNAVAILABLE_NO_DEVICE"
fi
if [[ "$KEEP_WORK_DIR" != "1" ]]; then rm -rf "$WORK"; else echo "Evidence retained: $WORK"; fi
