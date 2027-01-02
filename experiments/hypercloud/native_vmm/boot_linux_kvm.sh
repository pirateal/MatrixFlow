#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${RUNNER_TEMP:-/tmp}/matrixflow-linux-kvm"
mkdir -p "$ROOT"
cd "$ROOT"
IMAGE="$ROOT/debian-12-generic-amd64.qcow2"
SEED="$ROOT/seed.iso"
KEY="$ROOT/guest_key"
PIDFILE="$ROOT/qemu.pid"
SERIAL="$ROOT/serial.log"
REPORT="${GITHUB_WORKSPACE:-$ROOT}/matrixflow-linux-kvm-report.txt"
PORT=2222
cleanup() {
  if [[ -s "$PIDFILE" ]]; then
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

command -v qemu-system-x86_64 >/dev/null
command -v qemu-img >/dev/null
command -v cloud-localds >/dev/null
command -v ssh >/dev/null
command -v sysbench >/dev/null || { echo "Host sysbench missing"; exit 1; }
[[ -c /dev/kvm ]] || { echo "MATRIXFLOW_KVM_REQUIRED_FAIL: /dev/kvm absent"; exit 77; }
sudo test -r /dev/kvm && sudo test -w /dev/kvm || { echo "MATRIXFLOW_KVM_REQUIRED_FAIL: /dev/kvm inaccessible to sudo"; exit 77; }

echo "Downloading Debian 12 cloud guest..."
curl -fL --retry 3 -o "$IMAGE" https://cloud.debian.org/images/cloud/bookworm/latest/debian-12-generic-amd64.qcow2
qemu-img resize "$IMAGE" 8G
ssh-keygen -q -t ed25519 -N "" -f "$KEY"
PUBKEY="$(cat "$KEY.pub")"
cat > user-data <<EOF
#cloud-config
hostname: matrixflow-linux-guest
users:
  - name: debian
    groups: [sudo]
    shell: /bin/bash
    sudo: ALL=(ALL) NOPASSWD:ALL
    ssh_authorized_keys:
      - $PUBKEY
package_update: true
packages:
  - openssh-server
  - sysbench
  - build-essential
runcmd:
  - [ sh, -c, "systemctl enable --now ssh" ]
  - [ sh, -c, "touch /var/tmp/matrixflow-cloud-init-ready" ]
EOF
cat > meta-data <<EOF
instance-id: matrixflow-kvm-guest-001
local-hostname: matrixflow-linux-guest
EOF
cloud-localds "$SEED" user-data meta-data

echo "Starting real Debian Linux guest with hardware KVM acceleration..."
sudo qemu-system-x86_64 \
  -accel kvm -cpu host -smp 2 -m 2048 \
  -machine q35 -drive "file=$IMAGE,if=virtio,format=qcow2,cache=none" \
  -drive "file=$SEED,if=virtio,format=raw,readonly=on" \
  -netdev user,id=net0,hostfwd=tcp:127.0.0.1:$PORT-:22 \
  -device virtio-net-pci,netdev=net0 -serial "file:$SERIAL" \
  -display none -monitor none -daemonize -pidfile "$PIDFILE"
# QEMU opens the serial log as root; hand it back to the runner so the
# artifact uploader can read it after the guest shuts down.
sudo chown "$(id -u):$(id -g)" "$SERIAL"
chmod 0644 "$SERIAL"

SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=3 debian@127.0.0.1)
ready=0
for _ in $(seq 1 180); do
  if "${SSH[@]}" "test -f /var/tmp/matrixflow-cloud-init-ready" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "MATRIXFLOW_GUEST_BOOT_FAIL"
  tail -n 100 "$SERIAL" || true
  exit 1
fi

{
  echo "MATRIXFLOW_LINUX_KVM_GUEST_PASS"
  echo "backend=KVM acceleration=hardware guest=Debian-12 architecture=x86_64 vcpus=2 ram_mib=2048"
  echo "--- guest identity ---"
  "${SSH[@]}" "uname -a; lscpu | grep -E 'Architecture|CPU(s):|Model name|Hypervisor vendor|Virtualization'"
  echo "--- guest CPU benchmark (sysbench, 2 threads, 15 seconds) ---"
  "${SSH[@]}" "sysbench cpu --threads=2 --time=15 --cpu-max-prime=20000 run"
  echo "--- guest memory benchmark (sysbench, 2 threads, 15 seconds) ---"
  "${SSH[@]}" "sysbench memory --threads=2 --time=15 --memory-block-size=1M --memory-total-size=100G run"
  echo "--- guest filesystem benchmark (virtio disk, 256 MiB test file) ---"
  "${SSH[@]}" "sysbench fileio --file-total-size=256M --file-test-mode=rndrw prepare && sysbench fileio --file-total-size=256M --file-test-mode=rndrw --time=15 --threads=2 run && sysbench fileio --file-total-size=256M --file-test-mode=rndrw cleanup"
  echo "--- host identity and baseline ---"
  uname -a
  lscpu | grep -E 'Architecture|CPU(s):|Model name|Virtualization'
  echo "--- host CPU benchmark (sysbench, 2 threads, 15 seconds) ---"
  sysbench cpu --threads=2 --time=15 --cpu-max-prime=20000 run
} | tee "$REPORT"

echo "MATRIXFLOW_LINUX_KVM_BENCHMARK_COMPLETE report=$REPORT"
