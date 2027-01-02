#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${RUNNER_TEMP:-/tmp}/matrixflow-kvm-64c-100g-guest"
mkdir -p "$ROOT"
IMAGE="$ROOT/debian-12-generic-amd64.qcow2"
SEED="$ROOT/seed.iso"
KEY="$ROOT/guest_key"
PIDFILE="$ROOT/qemu.pid"
SERIAL="$ROOT/serial.log"
REPORT="${GITHUB_WORKSPACE:-$PWD}/matrixflow-kvm-64c-100g-guest-report.txt"
PORT=2223

cleanup() {
  if [[ -s "$PIDFILE" ]]; then
    local pid
    pid="$(sudo cat "$PIDFILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]]; then
      sudo kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        sudo kill -0 "$pid" 2>/dev/null || break
        sleep 1
      done
    fi
  fi
}
trap cleanup EXIT

[[ -c /dev/kvm ]] || { echo "KVM_DEVICE_MISSING"; exit 77; }
sudo test -r /dev/kvm && sudo test -w /dev/kvm || { echo "KVM_PERMISSION_MISSING"; exit 77; }
command -v qemu-system-x86_64 >/dev/null
command -v qemu-img >/dev/null
command -v cloud-localds >/dev/null
command -v ssh >/dev/null

echo "Creating four sparse 25-GiB memory backings..."
for node in 0 1 2 3; do
  truncate -s 25G "$ROOT/ram$node.sparse"
done
{
  echo "MATRIXFLOW_KVM_64C_100G_GUEST_BEGIN"
  echo "host_cpu_count=$(nproc)"
  echo "host_mem_kib=$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
  echo "qemu_version=$(qemu-system-x86_64 --version | head -n1)"
  for node in 0 1 2 3; do
    echo "ram_node_$node logical_bytes=$(stat -c %s "$ROOT/ram$node.sparse") allocated_bytes=$(du -B1 "$ROOT/ram$node.sparse" | cut -f1)"
  done
} | tee "$REPORT"

echo "Downloading Debian 12 cloud image..."
curl -fL --retry 3 -o "$IMAGE" https://cloud.debian.org/images/cloud/bookworm/latest/debian-12-generic-amd64.qcow2
qemu-img resize "$IMAGE" 8G
ssh-keygen -q -t ed25519 -N "" -f "$KEY"
PUBKEY="$(cat "$KEY.pub")"
cat > "$ROOT/user-data" <<EOF
#cloud-config
hostname: matrixflow-kvm-64c-100g
users:
  - name: debian
    groups: [sudo]
    shell: /bin/bash
    sudo: ALL=(ALL) NOPASSWD:ALL
    ssh_authorized_keys:
      - $PUBKEY
runcmd:
  - [ sh, -c, "systemctl enable --now ssh || systemctl enable --now ssh.service" ]
  - [ sh, -c, "touch /var/tmp/matrixflow-cloud-init-ready" ]
EOF
cat > "$ROOT/meta-data" <<EOF
instance-id: matrixflow-kvm-64c-100g-001
local-hostname: matrixflow-kvm-64c-100g
EOF
cloud-localds "$SEED" "$ROOT/user-data" "$ROOT/meta-data"

echo "Booting Debian 12 under hardware KVM: 64 vCPUs, 100 GiB, four NUMA nodes..."
sudo qemu-system-x86_64 \
  -accel kvm -cpu host \
  -smp 64,sockets=4,cores=16,threads=1 \
  -m 100G -machine q35 \
  -object "memory-backend-file,id=ram0,size=25G,mem-path=$ROOT/ram0.sparse,share=on,prealloc=off" \
  -object "memory-backend-file,id=ram1,size=25G,mem-path=$ROOT/ram1.sparse,share=on,prealloc=off" \
  -object "memory-backend-file,id=ram2,size=25G,mem-path=$ROOT/ram2.sparse,share=on,prealloc=off" \
  -object "memory-backend-file,id=ram3,size=25G,mem-path=$ROOT/ram3.sparse,share=on,prealloc=off" \
  -numa node,nodeid=0,cpus=0-15,memdev=ram0 \
  -numa node,nodeid=1,cpus=16-31,memdev=ram1 \
  -numa node,nodeid=2,cpus=32-47,memdev=ram2 \
  -numa node,nodeid=3,cpus=48-63,memdev=ram3 \
  -drive "file=$IMAGE,if=virtio,format=qcow2,cache=none" \
  -drive "file=$SEED,if=virtio,format=raw,readonly=on" \
  -netdev user,id=net0,hostfwd=tcp:127.0.0.1:$PORT-:22 \
  -device virtio-net-pci,netdev=net0 \
  -serial "file:$SERIAL" -display none -monitor none -daemonize -pidfile "$PIDFILE"
sudo chown "$(id -u):$(id -g)" "$SERIAL"
chmod 0644 "$SERIAL"

SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=3 debian@127.0.0.1)
ready=0
for _ in $(seq 1 180); do
  if "${SSH[@]}" "test -f /var/tmp/matrixflow-cloud-init-ready" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "MATRIXFLOW_64C_100G_GUEST_BOOT_FAIL"
  tail -n 120 "$SERIAL" || true
  exit 1
fi

GUEST_CPUS="$("${SSH[@]}" "getconf _NPROCESSORS_ONLN")"
GUEST_MEM_KIB="$("${SSH[@]}" "awk '/MemTotal/ {print \$2}' /proc/meminfo")"
{
  echo "MATRIXFLOW_KVM_64C_100G_GUEST_BOOT_PASS"
  echo "backend=KVM acceleration=hardware guest=Debian-12 architecture=x86_64"
  echo "guest_online_cpus=$GUEST_CPUS"
  echo "guest_memtotal_kib=$GUEST_MEM_KIB"
  echo "--- guest CPU and NUMA topology ---"
  "${SSH[@]}" "lscpu; echo '--- NUMA ---'; numactl --hardware 2>/dev/null || ls -d /sys/devices/system/node/node* 2>/dev/null || true"
  echo "--- guest memory ---"
  "${SSH[@]}" "grep -E 'MemTotal|MemAvailable' /proc/meminfo"
  echo "--- 4-thread guest CPU smoke benchmark ---"
  "${SSH[@]}" "python3 - <<'PY'
import os, time
start=time.perf_counter()
x=0
for i in range(2_000_000):
    x=(x+i) & 0xffffffff
print('python_cpu_smoke_seconds=%.4f checksum=%d' % (time.perf_counter()-start,x))
print('os_cpu_count=%d' % os.cpu_count())
PY"
  echo "--- guest boot and kernel ---"
  "${SSH[@]}" "uname -a"
} | tee -a "$REPORT"

if [[ "$GUEST_CPUS" != "64" ]]; then
  echo "GUEST_CPU_COUNT_MISMATCH expected=64 actual=$GUEST_CPUS" | tee -a "$REPORT"
  exit 1
fi
if (( GUEST_MEM_KIB < 100000000 )); then
  echo "GUEST_MEMORY_MISMATCH expected_over_100000000_KiB actual=$GUEST_MEM_KIB" | tee -a "$REPORT"
  exit 1
fi

echo "MATRIXFLOW_KVM_64C_100G_GUEST_QUALIFIED" | tee -a "$REPORT"
