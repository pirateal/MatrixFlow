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
mkdir -p "$WORK_DIR/images"
case "$ARCH" in
  x86_64) TARGET_FLAGS=(-march=x86-64) ;;
  aarch64) TARGET_FLAGS=(-march=armv8-a) ;;
esac
cc -O3 -static -std=c11 -Wall -Wextra -Werror "${TARGET_FLAGS[@]}" \
  experiments/hypercloud/guest_compute_bench.c -o "$WORK_DIR/guest-bench"
"$WORK_DIR/guest-bench" > "$WORK_DIR/native-bench.json"
sudo env HYPERCLOUD_GUEST_BENCH_BIN="$WORK_DIR/guest-bench" \
  bash experiments/hypercloud/build_busybox_vm_image.sh ci-minimal "$WORK_DIR/images" 16M
sudo chown -R "$(id -u):$(id -g)" "$WORK_DIR/images"
python3 - "$WORK_DIR/vm-spec.json" "$ARCH" <<'PY'
import json, sys
path, arch = sys.argv[1:]
with open(path, "w", encoding="utf-8") as stream:
    json.dump({"architecture": arch}, stream)
PY

PYTHONPATH="experiments/hypercloud" python3 - "$WORK_DIR/vm-spec.json" "$WORK_DIR" <<'PY'
import json, sys, time
from pathlib import Path
from vm_control import VmCommandQueue
from vm_worker import VmWorkerExecutor
from microvm_manager import MicroVmManager

spec_path, work = sys.argv[1:]
root = Path(work)
spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
database = root / "pool.sqlite3"
logs = root / "logs"
image_root = root / "images"
state_root = root / "vm-state"
queue = VmCommandQueue(database, lease_seconds=30)
executor = VmWorkerExecutor(image_root, state_root, database, logs,
                            max_vcpus=2, max_memory_mb=1024)
architecture = spec["architecture"]

# Queue a typed create request exactly as the controller does. The worker
# resolves the immutable image ID locally and creates a private writable disk.
queued = queue.enqueue_create(
    "e2e-create-" + architecture, "ci-minimal", architecture,
    vcpus=1, memory_mb=256, acceleration="tcg", timeout_seconds=60,
)
lease = queue.claim("e2e-worker-" + architecture, architecture)
if not lease or lease["command_id"] != queued["command_id"]:
    raise SystemExit("worker did not claim the queued VM create request")
result = executor.execute(lease)
queue.finish(lease["command_id"], "e2e-worker-" + architecture,
              lease["lease_token"], result)
vm_id = result["vm_id"]
manager = MicroVmManager(database, logs, max_total_vcpus=2, max_total_memory_mb=1024)
started = manager.status(vm_id)
if started["state"] != "running":
    raise SystemExit("worker executor did not report running after start")
log = Path(started["log_path"])
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    if log.exists() and "MATRIXFLOW_HYPERCLOUD_MANAGER_GUEST_RUNNING" in log.read_text(errors="replace"):
        break
    if not manager.status(vm_id)["running"]:
        raise SystemExit("QEMU guest exited before emitting its running marker")
    time.sleep(0.1)
else:
    raise SystemExit("guest running marker was not observed")

benchmark_deadline = time.monotonic() + 60
while time.monotonic() < benchmark_deadline:
    if log.exists() and "MATRIXFLOW_HYPERCLOUD_GUEST_BENCH_COMPLETE" in log.read_text(errors="replace"):
        break
    if not manager.status(vm_id)["running"]:
        raise SystemExit("guest exited before completing compute benchmark")
    time.sleep(0.1)
else:
    raise SystemExit("guest compute benchmark did not complete")

native_report = json.loads((root / "native-bench.json").read_text(encoding="utf-8"))
serial_text = log.read_text(errors="replace")
guest_line = next(
    (line.strip() for line in serial_text.splitlines()
     if '"schema":"matrixflow-hypercloud-guest-gemm-v1"' in line),
    None,
)
if guest_line is None:
    raise SystemExit("guest compute benchmark JSON was not found in serial log")
guest_report = json.loads(guest_line)
if not native_report.get("correct") or not guest_report.get("correct"):
    raise SystemExit("native or guest compute benchmark failed correctness")
if native_report["checksum"] != guest_report["checksum"]:
    raise SystemExit("native and QEMU guest checksums differ")
summary = {
    "schema": "matrixflow-hypercloud-host-vs-guest-v1",
    "architecture": architecture,
    "qemu_acceleration": "tcg",
    "native": native_report,
    "guest": guest_report,
    "guest_slowdown_vs_native": guest_report["elapsed_seconds"] / native_report["elapsed_seconds"],
}
(root / "guest-bench.json").write_text(
    json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8"
)
print(
    "MATRIXFLOW_HYPERCLOUD_GUEST_COMPUTE_BENCH_PASS "
    f"native_gops={native_report['gops']:.6f} "
    f"guest_gops={guest_report['gops']:.6f} "
    f"guest_slowdown={summary['guest_slowdown_vs_native']:.2f}x",
    flush=True,
)

# Recreate both the worker executor and manager, then deliver a leased stop
# command. This verifies the same durable command path can stop a recovered VM.
reopened_executor = VmWorkerExecutor(image_root, state_root, database, logs,
                                     max_vcpus=2, max_memory_mb=1024)
reopened = MicroVmManager(database, logs, max_total_vcpus=2, max_total_memory_mb=1024)
if not reopened.status(vm_id)["running"]:
    raise SystemExit("fresh manager could not recover running VM metadata")
stop_request = queue.enqueue_stop("e2e-stop-" + architecture, vm_id,
                                  "e2e-worker-" + architecture)
stop_lease = queue.claim("e2e-worker-" + architecture, architecture)
if not stop_lease or stop_lease["command_id"] != stop_request["command_id"]:
    raise SystemExit("worker did not claim the queued VM stop request")
stop_result = reopened_executor.execute(stop_lease)
queue.finish(stop_lease["command_id"], "e2e-worker-" + architecture,
              stop_lease["lease_token"], stop_result)
if stop_result["state"] != "stopped":
    raise SystemExit("worker executor did not stop recovered VM")
print("MATRIXFLOW_HYPERCLOUD_REMOTE_VM_COMMAND_START_GUEST_RECOVER_STOP_PASS", flush=True)
PY
