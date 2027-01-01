#!/usr/bin/env bash
# Launch a long-lived minimal guest through MicroVmManager, inspect it from a
# fresh manager instance, then stop it through the durable PID record.
set -Eeuo pipefail
ARCH="${1:-}"
WORK_DIR="${2:-$(mktemp -d)}"
KEEP_WORK_DIR="${KEEP_WORK_DIR:-0}"
case "$ARCH" in
  x86_64) QEMU_BIN="qemu-system-x86_64" ;;
  aarch64) QEMU_BIN="qemu-system-aarch64" ;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 2 ;;
esac
cleanup() { if [[ "$KEEP_WORK_DIR" != "1" ]]; then rm -rf "$WORK_DIR"; else echo "Keeping manager test files in $WORK_DIR"; fi; }
trap cleanup EXIT
for tool in "$QEMU_BIN" busybox cpio gzip truncate timeout python3; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 3; }; done
[[ "$ARCH" == "$(uname -m)" ]] || { echo "Refusing cross-architecture guest." >&2; exit 4; }
mkdir -p "$WORK_DIR/rootfs"/{bin,dev,proc,sys}
ROOTFS="$WORK_DIR/rootfs"
KERNEL="$(find /boot -maxdepth 1 -type f -name 'vmlinuz-*' -print 2>/dev/null | sort | tail -n 1)"
[[ -n "$KERNEL" ]] || { echo "No host kernel image found under /boot." >&2; exit 5; }
install -m 0755 "$(command -v busybox)" "$ROOTFS/bin/busybox"
for applet in sh mount sleep uname; do ln -sf busybox "$ROOTFS/bin/$applet"; done
sudo mknod -m 600 "$ROOTFS/dev/console" c 5 1
sudo mknod -m 666 "$ROOTFS/dev/null" c 1 3
cat > "$ROOTFS/init" <<'INIT'
#!/bin/sh
export PATH=/bin
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mount -t proc proc /proc
mount -t sysfs sysfs /sys
echo "MATRIXFLOW_HYPERCLOUD_MANAGER_GUEST_RUNNING"
while true; do sleep 1; done
INIT
chmod 0755 "$ROOTFS/init"
sudo chown -R root:root "$ROOTFS"
(cd "$ROOTFS"; find . -print0 | cpio --null -o --format=newc 2>/dev/null | gzip -1) > "$WORK_DIR/initramfs.cpio.gz"
sudo cp "$KERNEL" "$WORK_DIR/guest-kernel"
sudo chown "$(id -u):$(id -g)" "$WORK_DIR/guest-kernel"
chmod 0644 "$WORK_DIR/guest-kernel"
truncate -s 16M "$WORK_DIR/guest-disk.raw"
python3 - "$WORK_DIR/vm-spec.json" "$ARCH" "$WORK_DIR/guest-kernel" "$WORK_DIR/initramfs.cpio.gz" "$WORK_DIR/guest-disk.raw" <<'PY'
import json, sys
path, arch, kernel, initramfs, disk = sys.argv[1:]
spec = {
    "vm_id": "manager-e2e-" + arch,
    "architecture": arch,
    "vcpus": 1,
    "memory_mb": 256,
    "kernel_path": kernel,
    "initramfs_path": initramfs,
    "disk_path": disk,
    "acceleration": "tcg",
    "timeout_seconds": 60,
    "network": "none",
}
with open(path, "w", encoding="utf-8") as stream:
    json.dump(spec, stream, indent=2)
PY

PYTHONPATH="experiments/hypercloud" python3 - "$WORK_DIR/vm-spec.json" "$WORK_DIR" <<'PY'
import json, sys, time
from pathlib import Path
from microvm_manager import MicroVmManager

spec_path, work = sys.argv[1:]
root = Path(work)
spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
database = root / "pool.sqlite3"
logs = root / "logs"
manager = MicroVmManager(database, logs, max_total_vcpus=2, max_total_memory_mb=1024)
started = manager.start(spec)
if started["state"] != "running":
    raise SystemExit("manager did not report running after start")
log = Path(started["log_path"])
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    if log.exists() and "MATRIXFLOW_HYPERCLOUD_MANAGER_GUEST_RUNNING" in log.read_text(errors="replace"):
        break
    if not manager.status(spec["vm_id"])["running"]:
        raise SystemExit("QEMU guest exited before emitting its running marker")
    time.sleep(0.1)
else:
    raise SystemExit("guest running marker was not observed")
# Simulate a manager process restart: construct a fresh manager over the same
# HardwarePool-compatible SQLite database and recover the live VM by PID/name.
reopened = MicroVmManager(database, logs, max_total_vcpus=2, max_total_memory_mb=1024)
recovered = reopened.status(spec["vm_id"])
if not recovered["running"]:
    raise SystemExit("fresh manager could not recover running VM metadata")
stopped = reopened.stop(spec["vm_id"])
if stopped["state"] != "stopped":
    raise SystemExit("fresh manager did not stop the VM")
print("MATRIXFLOW_HYPERCLOUD_MICROVM_MANAGER_START_RECOVER_STOP_PASS", flush=True)
PY
