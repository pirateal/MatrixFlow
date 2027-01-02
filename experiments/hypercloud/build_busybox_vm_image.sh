#!/usr/bin/env bash
# Build a minimal, same-architecture BusyBox guest image for MatrixFlow HyperCloud.
# Run as root so the initramfs can contain /dev/console and /dev/null device nodes.
set -Eeuo pipefail
IMAGE_ID="${1:-}"
IMAGE_ROOT="${2:-/var/lib/matrixflow/vm-images}"
DISK_SIZE="${3:-64M}"
if [[ ! "$IMAGE_ID" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$ ]]; then
  echo "Usage: sudo $0 IMAGE_ID [IMAGE_ROOT] [DISK_SIZE]" >&2
  exit 2
fi
if [[ "$(id -u)" != "0" ]]; then
  echo "Run this builder with sudo; it creates device nodes inside the initramfs." >&2
  exit 3
fi
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) QEMU_BIN="qemu-system-x86_64" ;;
  aarch64) QEMU_BIN="qemu-system-aarch64" ;;
  *) echo "Unsupported worker architecture: $ARCH" >&2; exit 4 ;;
esac
for tool in "$QEMU_BIN" busybox cpio gzip truncate find install; do
  command -v "$tool" >/dev/null || { echo "Missing required tool: $tool" >&2; exit 5; }
done
KERNEL="/boot/vmlinuz-$(uname -r)"
if [[ ! -f "$KERNEL" ]]; then
  KERNEL="$(find /boot -maxdepth 1 -type f -name 'vmlinuz-*' -print | sort | tail -n 1)"
fi
[[ -n "$KERNEL" && -f "$KERNEL" ]] || { echo "No Linux kernel image found under /boot." >&2; exit 6; }
mkdir -p "$IMAGE_ROOT"
IMAGE_ROOT="$(realpath "$IMAGE_ROOT")"
DEST="$IMAGE_ROOT/$IMAGE_ID"
[[ ! -e "$DEST" ]] || { echo "Image already exists: $DEST (refusing overwrite)." >&2; exit 7; }
STAGE="$(mktemp -d)"
cleanup() { rm -rf "$STAGE"; }
trap cleanup EXIT
ROOTFS="$STAGE/rootfs"
mkdir -p "$ROOTFS"/{bin,dev,proc,sys}
install -m 0755 "$(command -v busybox)" "$ROOTFS/bin/busybox"
if [[ -n "${HYPERCLOUD_GUEST_BENCH_BIN:-}" ]]; then
  [[ -f "$HYPERCLOUD_GUEST_BENCH_BIN" ]] || { echo "Guest benchmark binary not found." >&2; exit 8; }
  install -m 0755 "$HYPERCLOUD_GUEST_BENCH_BIN" "$ROOTFS/bin/guest-bench"
fi
if [[ -n "${HYPERCLOUD_GUEST_SERVICE_BIN:-}" ]]; then
  [[ -f "$HYPERCLOUD_GUEST_SERVICE_BIN" ]] || { echo "Guest service binary not found." >&2; exit 9; }
  busybox --list | grep -qx ip || { echo "BusyBox ip applet is required for guest networking." >&2; exit 10; }
  install -m 0755 "$HYPERCLOUD_GUEST_SERVICE_BIN" "$ROOTFS/bin/guest-echo"
  ln -s busybox "$ROOTFS/bin/ip"
fi
for applet in sh mount sleep uname; do ln -s busybox "$ROOTFS/bin/$applet"; done
mknod -m 600 "$ROOTFS/dev/console" c 5 1
mknod -m 666 "$ROOTFS/dev/null" c 1 3
cat > "$ROOTFS/init" <<'INIT'
#!/bin/sh
export PATH=/bin
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mount -t proc proc /proc
mount -t sysfs sysfs /sys
echo "MATRIXFLOW_HYPERCLOUD_MANAGER_GUEST_RUNNING"
echo "MatrixFlow HyperCloud minimal guest is running."
if [ -x /bin/guest-bench ]; then
  echo "MATRIXFLOW_HYPERCLOUD_GUEST_BENCH_START"
  /bin/guest-bench
  echo "MATRIXFLOW_HYPERCLOUD_GUEST_BENCH_COMPLETE"
fi
if [ -x /bin/guest-echo ]; then
  ip link set lo up
  ip link set eth0 up
  ip addr add 10.0.2.15/24 dev eth0
  ip route add default via 10.0.2.2
  /bin/guest-echo &
  echo "MATRIXFLOW_HYPERCLOUD_GUEST_TCP_ECHO_READY port=19391"
fi
while true; do sleep 1; done
INIT
chmod 0755 "$ROOTFS/init"
(cd "$ROOTFS"; find . -print0 | cpio --null -o --format=newc 2>/dev/null | gzip -1) > "$STAGE/initramfs"
install -m 0644 "$KERNEL" "$STAGE/kernel"
truncate -s "$DISK_SIZE" "$STAGE/disk.raw"
READY="$STAGE/image"
mkdir "$READY"
install -m 0644 "$STAGE/kernel" "$READY/kernel"
install -m 0644 "$STAGE/initramfs" "$READY/initramfs"
install -m 0644 "$STAGE/disk.raw" "$READY/disk.raw"
chmod 0755 "$READY"
mv "$READY" "$DEST"
echo "MATRIXFLOW_VM_IMAGE_READY image_id=$IMAGE_ID architecture=$ARCH path=$DEST disk_size=$DISK_SIZE"
