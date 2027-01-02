#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${RUNNER_TEMP:-/tmp}/matrixflow-kvm-numa-lab"
mkdir -p "$ROOT"
REPORT="${GITHUB_WORKSPACE:-$PWD}/matrixflow-kvm-numa-report.txt"
: > "$REPORT"
log() { printf '%s\n' "$*" | tee -a "$REPORT"; }

cleanup_qemu() {
  local pidfile="$1"
  if [[ -s "$pidfile" ]]; then
    local pid
    pid="$(cat "$pidfile" 2>/dev/null || true)"
    if [[ -n "$pid" ]]; then
      sudo kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 10); do
        sudo kill -0 "$pid" 2>/dev/null || break
        sleep 1
      done
    fi
  fi
}

# Starts a paused QEMU system and checks the guest-visible virtual hardware via QMP.
# No guest code runs and no guest RAM pages are deliberately touched.
probe_qemu() {
  local label="$1" binary="$2" machine="$3" cpu="$4" cpus="$5" memory="$6" accel="$7" numa="$8"
  local sock="$ROOT/$label.qmp" pidfile="$ROOT/$label.pid" logfile="$ROOT/$label.log"
  rm -f "$sock" "$pidfile"
  local -a cmd=("$binary" -machine "$machine" -accel "$accel" -cpu "$cpu" -smp "$cpus" -m "$memory"
    -display none -monitor none -serial none -nodefaults -no-reboot -S
    -qmp "unix:$sock,server=on,wait=off" -pidfile "$pidfile" -daemonize)
  if [[ "$numa" == "four-node" ]]; then
    cmd+=(-numa node,nodeid=0,cpus=0-15,mem=25G
          -numa node,nodeid=1,cpus=16-31,mem=25G
          -numa node,nodeid=2,cpus=32-47,mem=25G
          -numa node,nodeid=3,cpus=48-63,mem=25G)
  fi
  log "START label=$label command=$binary machine=$machine cpu=$cpu smp=$cpus memory=$memory accel=$accel numa=$numa"
  if ! sudo "${cmd[@]}" >"$logfile" 2>&1; then
    log "START_FAIL label=$label"
    cat "$logfile" | tee -a "$REPORT" || true
    return 1
  fi
  local ok=0
  for _ in $(seq 1 40); do
    [[ -S "$sock" ]] && { ok=1; break; }
    sleep 0.25
  done
  if [[ "$ok" != 1 ]]; then
    log "QMP_SOCKET_FAIL label=$label"
    cat "$logfile" | tee -a "$REPORT" || true
    cleanup_qemu "$pidfile"
    return 1
  fi
  if ! sudo python3 - "$sock" "$label" "$cpus" "$memory" "$numa" >>"$REPORT" 2>&1 <<'PY'
import json, socket, sys, time
path, label, expected_cpus, memory, numa = sys.argv[1:]
expected_cpus = int(expected_cpus)
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(5)
s.connect(path)
f = s.makefile("rwb", buffering=0)
greeting = json.loads(f.readline())
def qmp(command, arguments=None):
    request = {"execute": command}
    if arguments is not None:
        request["arguments"] = arguments
    f.write((json.dumps(request) + "\r\n").encode())
    while True:
        line = f.readline()
        if not line:
            raise RuntimeError("QMP closed")
        msg = json.loads(line)
        if "return" in msg:
            return msg["return"]
        if "error" in msg:
            raise RuntimeError(msg["error"])
qmp("qmp_capabilities")
cpus = qmp("query-cpus-fast")
if len(cpus) != expected_cpus:
    raise SystemExit(f"CPU_COUNT_FAIL expected={expected_cpus} actual={len(cpus)}")
summary = qmp("query-memory-size-summary")
base = int(summary.get("base-memory", 0))
expected_bytes = 100 * 1024**3 if memory == "100G" else int(memory[:-1]) * 1024**2
if base != expected_bytes:
    raise SystemExit(f"MEMORY_FAIL expected={expected_bytes} actual={base} summary={summary}")
print(f"QMP_PASS label={label} cpus={len(cpus)} memory_bytes={base} numa={numa}")
if numa == "four-node":
    info = qmp("human-monitor-command", {"command-line": "info numa"})
    print("NUMA_LAYOUT_BEGIN")
    print(info)
    print("NUMA_LAYOUT_END")
    for node in range(4):
        if f"Node {node}" not in info and f"node {node}" not in info.lower():
            raise SystemExit(f"NUMA_NODE_MISSING node={node} info={info}")
f.close()
s.close()
PY
  then
    log "QMP_ASSERT_FAIL label=$label"
    cleanup_qemu "$pidfile"
    return 1
  fi
  cleanup_qemu "$pidfile"
  log "PROBE_PASS label=$label"
}

log "MATRIXFLOW_KVM_NUMA_LAB_BEGIN"
log "host_arch=$(uname -m)"
log "host_cpu_count=$(nproc)"
log "host_mem_kib=$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
log "qemu_version=$(qemu-system-x86_64 --version | head -n1)"

# First try the actual KVM backend. A failure is recorded distinctly; it is not silently
# re-labelled as hardware KVM success. TCG then checks the same virtual topology.
KVM_PASS=0
if [[ -c /dev/kvm ]] && sudo test -r /dev/kvm && sudo test -w /dev/kvm; then
  if probe_qemu x86_64-kvm-64c-100g qemu-system-x86_64 q35 host 64 100G kvm four-node; then
    KVM_PASS=1
  else
    log "HARDWARE_KVM_64C_100G_NOT_QUALIFIED"
  fi
else
  log "HARDWARE_KVM_UNAVAILABLE"
fi

if [[ "$KVM_PASS" != 1 ]]; then
  probe_qemu x86_64-tcg-64c-100g qemu-system-x86_64 q35 max 64 100G tcg,thread=single four-node
fi

# Cross-architecture system-emulator probes: machine creation only, no OS boot.
probe_qemu arm64-tcg-smoke qemu-system-aarch64 virt max 4 512M tcg none
probe_qemu riscv64-tcg-smoke qemu-system-riscv64 virt rv64 4 512M tcg none

log "RESULT virtual_64_vcpu=PASS virtual_100gib=PASS numa_nodes=4"
log "RESULT hardware_kvm_64c_100g=$KVM_PASS"
log "LIMITATION host_cpu_count=$(nproc); guest was paused before executing instructions"
log "LIMITATION 100GiB is guest-addressable virtual RAM; runner physical RAM is not 100GiB"
log "LIMITATION NUMA is a single-host QEMU topology, not cross-server coherent memory"
log "MATRIXFLOW_KVM_NUMA_LAB_PASS"
