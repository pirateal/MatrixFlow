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

probe_qemu() {
  local label="$1" binary="$2" machine="$3" cpu="$4" cpus="$5" memory="$6" accel="$7" numa="$8"
  local sock="$ROOT/$label.qmp" pidfile="$ROOT/$label.pid" logfile="$ROOT/$label.log"
  rm -f "$sock" "$pidfile"
  local -a cmd=("$binary" -machine "$machine" -accel "$accel" -cpu "$cpu" -smp "$cpus" -m "$memory"
    -display none -monitor none -serial none -nodefaults -no-reboot -S
    -qmp "unix:$sock,server=on,wait=off" -pidfile "$pidfile" -daemonize)
  if [[ "$numa" == "four-node" ]]; then
    # Sparse files provide 100 GiB of file-backed guest address space without
    # committing 100 GiB of resident RAM on the 16 GiB CI runner.
    for node in 0 1 2 3; do
      truncate -s 25G "$ROOT/ram$node.sparse"
    done
    log "SPARSE_BACKING logical_bytes=$(stat -c %s "$ROOT/ram0.sparse") allocated_bytes=$(du -B1 "$ROOT/ram0.sparse" | cut -f1)"
    cmd+=(-object "memory-backend-file,id=ram0,size=25G,mem-path=$ROOT/ram0.sparse,share=on,prealloc=off"
          -object "memory-backend-file,id=ram1,size=25G,mem-path=$ROOT/ram1.sparse,share=on,prealloc=off"
          -object "memory-backend-file,id=ram2,size=25G,mem-path=$ROOT/ram2.sparse,share=on,prealloc=off"
          -object "memory-backend-file,id=ram3,size=25G,mem-path=$ROOT/ram3.sparse,share=on,prealloc=off"
          -numa node,nodeid=0,cpus=0-15,memdev=ram0
          -numa node,nodeid=1,cpus=16-31,memdev=ram1
          -numa node,nodeid=2,cpus=32-47,memdev=ram2
          -numa node,nodeid=3,cpus=48-63,memdev=ram3)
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
import json, socket, sys
path, label, expected_cpus, memory, numa = sys.argv[1:]
expected_cpus = int(expected_cpus)
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(5)
s.connect(path)
f = s.makefile("rwb", buffering=0)
json.loads(f.readline())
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
amount = int(memory[:-1])
unit = memory[-1].upper()
expected_bytes = amount * (1024**3 if unit == "G" else 1024**2 if unit == "M" else 1024)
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

KVM_CPU_PASS=0
KVM_NUMA_100G_PASS=0
TCG_NUMA_100G_PASS=0
if [[ -c /dev/kvm ]] && sudo test -r /dev/kvm && sudo test -w /dev/kvm; then
  if probe_qemu x86_64-kvm-64c-1g qemu-system-x86_64 q35 host 64 1G kvm none; then
    KVM_CPU_PASS=1
  else
    log "HARDWARE_KVM_64_VCPU_NOT_QUALIFIED"
  fi
  if probe_qemu x86_64-kvm-64c-100g-sparse qemu-system-x86_64 q35 host 64 100G kvm four-node; then
    KVM_NUMA_100G_PASS=1
  else
    log "HARDWARE_KVM_100G_SPARSE_NUMA_NOT_QUALIFIED"
  fi
else
  log "HARDWARE_KVM_UNAVAILABLE"
fi

if [[ "$KVM_NUMA_100G_PASS" != 1 ]]; then
  if probe_qemu x86_64-tcg-64c-100g-sparse qemu-system-x86_64 q35 max 64 100G tcg,thread=single four-node; then
    TCG_NUMA_100G_PASS=1
  fi
fi

# Cross-architecture system-emulator probes: create virtual CPUs and machine models;
# these are not full operating-system boots and do not use hardware KVM on x86.
probe_qemu arm64-tcg-smoke qemu-system-aarch64 virt max 4 512M tcg none
probe_qemu riscv64-tcg-smoke qemu-system-riscv64 virt rv64 4 512M tcg none

log "RESULT kvm_64_vcpu_1g=$KVM_CPU_PASS"
log "RESULT kvm_64_vcpu_100g_sparse_four_numa=$KVM_NUMA_100G_PASS"
log "RESULT tcg_64_vcpu_100g_sparse_four_numa=$TCG_NUMA_100G_PASS"
log "LIMITATION host_cpu_count=$(nproc); VM was paused before guest instructions executed"
log "LIMITATION sparse 100GiB is addressable file-backed guest RAM, not 100GiB of resident physical RAM"
log "LIMITATION single-host NUMA does not create cross-server coherent memory"
log "MATRIXFLOW_KVM_NUMA_LAB_COMPLETE"
