#!/usr/bin/env bash
# Disposable guest-kernel smoke test; no KVM, networking, disk passthrough or privileged QEMU.
set -Eeuo pipefail
ARCH="${1:-}"
WORK_DIR="${2:-$(mktemp -d)}"
KEEP_WORK_DIR="${KEEP_WORK_DIR:-0}"
case "$ARCH" in
  x86_64) QEMU_BIN="qemu-system-x86_64"; MACHINE="q35"; CONSOLE="ttyS0" ;;
  aarch64) QEMU_BIN="qemu-system-aarch64"; MACHINE="virt"; CONSOLE="ttyAMA0" ;;
  *) echo "Unsupported guest architecture: $ARCH" >&2; exit 2 ;;
esac
cleanup() { if [[ "$KEEP_WORK_DIR" != "1" ]]; then rm -rf "$WORK_DIR"; else echo "Keeping test files in $WORK_DIR"; fi; }
trap cleanup EXIT
for tool in "$QEMU_BIN" busybox cpio timeout; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 3; }; done
mkdir -p "$WORK_DIR/rootfs"/{bin,dev,proc,sys}
ROOTFS="$WORK_DIR/rootfs"
KERNEL="$(find /boot -maxdepth 1 -type f -name 'vmlinuz-*' -print 2>/dev/null | sort | tail -n 1)"
[[ -n "$KERNEL" ]] || { echo "No host kernel image found under /boot." >&2; exit 4; }
HOST_ARCH="$(uname -m)"
[[ "$ARCH" == "$HOST_ARCH" ]] || { echo "Refusing cross-architecture guest: requested=$ARCH host=$HOST_ARCH" >&2; exit 5; }
install -m 0755 "$(command -v busybox)" "$ROOTFS/bin/busybox"
busybox --install -s "$ROOTFS/bin"
sudo cp "$ROOTFS/bin/busybox" "$ROOTFS/bin/sh"
sudo chmod 0755 "$ROOTFS/bin/sh"
sudo mknod -m 600 "$ROOTFS/dev/console" c 5 1
sudo mknod -m 666 "$ROOTFS/dev/null" c 1 3
cat > "$ROOTFS/init" <<'INIT'
#!/bin/sh
export PATH=/bin
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mount -t proc proc /proc
mount -t sysfs sysfs /sys
echo "MATRIXFLOW_HYPERCLOUD_GUEST_BOOT_OK"
echo "GUEST_ARCH=$(uname -m)"
echo "GUEST_KERNEL=$(uname -r)"
sync
poweroff -f
INIT
chmod 0755 "$ROOTFS/init"
sudo chown -R root:root "$ROOTFS"
(cd "$ROOTFS"; find . -print0 | cpio --null -o --format=newc 2>/dev/null | gzip -1) > "$WORK_DIR/initramfs.cpio.gz"
gzip -dc "$WORK_DIR/initramfs.cpio.gz" | cpio --quiet -it > "$WORK_DIR/initramfs.contents.txt"
grep -Eq '(^|/)init
# The hosted runner keeps /boot kernel images root-readable only. Copy the
# selected same-architecture kernel into the disposable work directory.
sudo cp "$KERNEL" "$WORK_DIR/guest-kernel"
sudo chown "$(id -u):$(id -g)" "$WORK_DIR/guest-kernel"
chmod 0644 "$WORK_DIR/guest-kernel"
QEMU_ARGS=(-nodefaults -machine "$MACHINE,accel=tcg" -cpu max -m 256M -smp 1 -kernel "$WORK_DIR/guest-kernel" -initrd "$WORK_DIR/initramfs.cpio.gz" -append "console=$CONSOLE rdinit=/init panic=-1" -display none -serial stdio -monitor none -no-reboot)
echo "Initramfs entries:"
cat "$WORK_DIR/initramfs.contents.txt"
ls -l "$ROOTFS/init" "$ROOTFS/bin/busybox" "$ROOTFS/bin/sh"
echo "Starting isolated $ARCH Linux guest under QEMU TCG."
echo "Host kernel image used as same-architecture guest kernel: $KERNEL"
set +e
timeout --signal=TERM --kill-after=5s 90s "$QEMU_BIN" "${QEMU_ARGS[@]}" 2>&1 | tee "$WORK_DIR/guest-serial.log"
QEMU_STATUS=${PIPESTATUS[0]}
set -e
if [[ "$QEMU_STATUS" -eq 124 || "$QEMU_STATUS" -eq 137 ]]; then echo "Guest failed to shut down within 90 seconds." >&2; exit 6; fi
if [[ "$QEMU_STATUS" -ne 0 ]]; then echo "QEMU exited with status $QEMU_STATUS." >&2; exit 7; fi
grep -q "MATRIXFLOW_HYPERCLOUD_GUEST_BOOT_OK" "$WORK_DIR/guest-serial.log" || { echo "Guest boot marker missing." >&2; exit 8; }
grep -q "GUEST_ARCH=" "$WORK_DIR/guest-serial.log" || { echo "Guest userspace architecture marker missing." >&2; exit 9; }
echo "MATRIXFLOW_HYPERCLOUD_QEMU_TCG_SMOKE_PASS"
 "$WORK_DIR/initramfs.contents.txt" || { echo "Initramfs is missing init." >&2; exit 10; }
grep -Eq '(^|/)bin/sh
# The hosted runner keeps /boot kernel images root-readable only. Copy the
# selected same-architecture kernel into the disposable work directory.
sudo cp "$KERNEL" "$WORK_DIR/guest-kernel"
sudo chown "$(id -u):$(id -g)" "$WORK_DIR/guest-kernel"
chmod 0644 "$WORK_DIR/guest-kernel"
QEMU_ARGS=(-nodefaults -machine "$MACHINE,accel=tcg" -cpu max -m 256M -smp 1 -kernel "$WORK_DIR/guest-kernel" -initrd "$WORK_DIR/initramfs.cpio.gz" -append "console=$CONSOLE rdinit=/init panic=-1" -display none -serial stdio -monitor none -no-reboot)
echo "Initramfs entries:"
cat "$WORK_DIR/initramfs.contents.txt"
ls -l "$ROOTFS/init" "$ROOTFS/bin/busybox" "$ROOTFS/bin/sh"
echo "Starting isolated $ARCH Linux guest under QEMU TCG."
echo "Host kernel image used as same-architecture guest kernel: $KERNEL"
set +e
timeout --signal=TERM --kill-after=5s 90s "$QEMU_BIN" "${QEMU_ARGS[@]}" 2>&1 | tee "$WORK_DIR/guest-serial.log"
QEMU_STATUS=${PIPESTATUS[0]}
set -e
if [[ "$QEMU_STATUS" -eq 124 || "$QEMU_STATUS" -eq 137 ]]; then echo "Guest failed to shut down within 90 seconds." >&2; exit 6; fi
if [[ "$QEMU_STATUS" -ne 0 ]]; then echo "QEMU exited with status $QEMU_STATUS." >&2; exit 7; fi
grep -q "MATRIXFLOW_HYPERCLOUD_GUEST_BOOT_OK" "$WORK_DIR/guest-serial.log" || { echo "Guest boot marker missing." >&2; exit 8; }
grep -q "GUEST_ARCH=" "$WORK_DIR/guest-serial.log" || { echo "Guest userspace architecture marker missing." >&2; exit 9; }
echo "MATRIXFLOW_HYPERCLOUD_QEMU_TCG_SMOKE_PASS"
 "$WORK_DIR/initramfs.contents.txt" || { echo "Initramfs is missing bin/sh." >&2; exit 11; }
# The hosted runner keeps /boot kernel images root-readable only. Copy the
# selected same-architecture kernel into the disposable work directory.
sudo cp "$KERNEL" "$WORK_DIR/guest-kernel"
sudo chown "$(id -u):$(id -g)" "$WORK_DIR/guest-kernel"
chmod 0644 "$WORK_DIR/guest-kernel"
QEMU_ARGS=(-nodefaults -machine "$MACHINE,accel=tcg" -cpu max -m 256M -smp 1 -kernel "$WORK_DIR/guest-kernel" -initrd "$WORK_DIR/initramfs.cpio.gz" -append "console=$CONSOLE rdinit=/init panic=-1" -display none -serial stdio -monitor none -no-reboot)
echo "Initramfs entries:"
cat "$WORK_DIR/initramfs.contents.txt"
ls -l "$ROOTFS/init" "$ROOTFS/bin/busybox" "$ROOTFS/bin/sh"
echo "Starting isolated $ARCH Linux guest under QEMU TCG."
echo "Host kernel image used as same-architecture guest kernel: $KERNEL"
set +e
timeout --signal=TERM --kill-after=5s 90s "$QEMU_BIN" "${QEMU_ARGS[@]}" 2>&1 | tee "$WORK_DIR/guest-serial.log"
QEMU_STATUS=${PIPESTATUS[0]}
set -e
if [[ "$QEMU_STATUS" -eq 124 || "$QEMU_STATUS" -eq 137 ]]; then echo "Guest failed to shut down within 90 seconds." >&2; exit 6; fi
if [[ "$QEMU_STATUS" -ne 0 ]]; then echo "QEMU exited with status $QEMU_STATUS." >&2; exit 7; fi
grep -q "MATRIXFLOW_HYPERCLOUD_GUEST_BOOT_OK" "$WORK_DIR/guest-serial.log" || { echo "Guest boot marker missing." >&2; exit 8; }
grep -q "GUEST_ARCH=" "$WORK_DIR/guest-serial.log" || { echo "Guest userspace architecture marker missing." >&2; exit 9; }
echo "MATRIXFLOW_HYPERCLOUD_QEMU_TCG_SMOKE_PASS"
