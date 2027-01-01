#!/usr/bin/env bash
# Tests a guest-visible virtio block device and data persistence across VM restarts.
set -Eeuo pipefail
ARCH="${1:-}"
WORK_DIR="${2:-$(mktemp -d)}"
KEEP_WORK_DIR="${KEEP_WORK_DIR:-0}"
case "$ARCH" in
  x86_64) QEMU_BIN="qemu-system-x86_64"; MACHINE="q35"; CONSOLE="ttyS0"; DISK_DEVICE="virtio-blk-pci" ;;
  aarch64) QEMU_BIN="qemu-system-aarch64"; MACHINE="virt"; CONSOLE="ttyAMA0"; DISK_DEVICE="virtio-blk-device" ;;
  *) echo "Unsupported guest architecture: $ARCH" >&2; exit 2 ;;
esac
cleanup() { if [[ "$KEEP_WORK_DIR" != "1" ]]; then rm -rf "$WORK_DIR"; else echo "Keeping test files in $WORK_DIR"; fi; }
trap cleanup EXIT
for tool in "$QEMU_BIN" busybox cpio timeout truncate; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 3; }; done
mkdir -p "$WORK_DIR/rootfs"/{bin,dev,proc,sys}
ROOTFS="$WORK_DIR/rootfs"
KERNEL="$(find /boot -maxdepth 1 -type f -name 'vmlinuz-*' -print 2>/dev/null | sort | tail -n 1)"
[[ -n "$KERNEL" ]] || { echo "No host kernel image found under /boot." >&2; exit 4; }
[[ "$ARCH" == "$(uname -m)" ]] || { echo "Refusing cross-architecture guest." >&2; exit 5; }

install -m 0755 "$(command -v busybox)" "$ROOTFS/bin/busybox"
for applet in sh mount uname sync poweroff dd grep; do ln -sf busybox "$ROOTFS/bin/$applet"; done
sudo mknod -m 600 "$ROOTFS/dev/console" c 5 1
sudo mknod -m 666 "$ROOTFS/dev/null" c 1 3
cat > "$ROOTFS/init" <<'INIT'
#!/bin/sh
export PATH=/bin
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mount -t proc proc /proc
mount -t sysfs sysfs /sys
if [ ! -b /dev/vda ]; then
  echo "MATRIXFLOW_HYPERCLOUD_VIRTIO_BLOCK_MISSING"
  poweroff -f
  exit 21
fi
if dd if=/dev/vda bs=512 skip=2048 count=1 2>/dev/null | grep -q "MATRIXFLOW_HYPERCLOUD_DISK_PERSISTED"; then
  echo "MATRIXFLOW_HYPERCLOUD_DISK_PERSISTENCE_OK"
else
  printf '%s' "MATRIXFLOW_HYPERCLOUD_DISK_PERSISTED" | dd of=/dev/vda bs=512 seek=2048 conv=notrunc 2>/dev/null
  sync
  echo "MATRIXFLOW_HYPERCLOUD_DISK_WRITE_OK"
fi
echo "MATRIXFLOW_HYPERCLOUD_GUEST_BOOT_OK"
poweroff -f
INIT
chmod 0755 "$ROOTFS/init"
sudo chown -R root:root "$ROOTFS"
(cd "$ROOTFS"; find . -print0 | cpio --null -o --format=newc 2>/dev/null | gzip -1) > "$WORK_DIR/initramfs.cpio.gz"
sudo cp "$KERNEL" "$WORK_DIR/guest-kernel"
sudo chown "$(id -u):$(id -g)" "$WORK_DIR/guest-kernel"
chmod 0644 "$WORK_DIR/guest-kernel"
truncate -s 16M "$WORK_DIR/guest-disk.raw"

QEMU_ARGS=(
  -nodefaults
  -machine "$MACHINE,accel=tcg"
  -cpu max
  -m 256M
  -smp 1
  -kernel "$WORK_DIR/guest-kernel"
  -initrd "$WORK_DIR/initramfs.cpio.gz"
  -append "console=$CONSOLE rdinit=/init panic=-1"
  -drive "file=$WORK_DIR/guest-disk.raw,if=none,id=vdisk,format=raw"
  -device "$DISK_DEVICE,drive=vdisk"
  -display none
  -serial stdio
  -monitor none
  -no-reboot
)

run_guest() {
  local pass="$1"
  local log="$WORK_DIR/guest-pass-$pass.log"
  echo "Starting $ARCH TCG guest pass $pass with a 16 MiB virtio disk."
  set +e
  timeout --signal=TERM --kill-after=5s 90s "$QEMU_BIN" "${QEMU_ARGS[@]}" 2>&1 | tee "$log"
  local status=${PIPESTATUS[0]}
  set -e
  if [[ "$status" -ne 0 ]]; then echo "QEMU pass $pass exited with status $status." >&2; exit 10; fi
  grep -q "MATRIXFLOW_HYPERCLOUD_GUEST_BOOT_OK" "$log" || { echo "Guest boot marker missing on pass $pass." >&2; exit 11; }
  if [[ "$pass" == "1" ]]; then
    grep -q "MATRIXFLOW_HYPERCLOUD_DISK_WRITE_OK" "$log" || {
      grep -q "MATRIXFLOW_HYPERCLOUD_VIRTIO_BLOCK_MISSING" "$log" && echo "Guest kernel lacks usable virtio block support." >&2
      exit 12
    }
  else
    grep -q "MATRIXFLOW_HYPERCLOUD_DISK_PERSISTENCE_OK" "$log" || { echo "Guest did not read back its disk marker after restart." >&2; exit 13; }
  fi
}
run_guest 1
run_guest 2
echo "MATRIXFLOW_HYPERCLOUD_VIRTIO_DISK_PERSISTENCE_PASS"
