#!/usr/bin/env bash
set -Eeuo pipefail

: "${OS_NAME:?OS_NAME is required}"
: "${OS_IMAGE_URL:?OS_IMAGE_URL is required}"
: "${OS_USER:?OS_USER is required}"
: "${OS_GROUP:?OS_GROUP is required}"
: "${OS_SERVICE:?OS_SERVICE is required}"

ROOT="${RUNNER_TEMP:-/tmp}/matrixflow-os-${OS_NAME}"
mkdir -p "$ROOT"
cd "$ROOT"
IMAGE="$ROOT/guest-image.qcow2"
SEED="$ROOT/seed.iso"
KEY="$ROOT/guest_key"
PIDFILE="$ROOT/qemu.pid"
SERIAL="$ROOT/serial.log"
REPORT="${GITHUB_WORKSPACE:-$ROOT}/matrixflow-os-${OS_NAME}-report.txt"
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
[[ -c /dev/kvm ]] || { echo "MATRIXFLOW_KVM_REQUIRED_FAIL: /dev/kvm absent"; exit 77; }
sudo test -r /dev/kvm && sudo test -w /dev/kvm || { echo "MATRIXFLOW_KVM_REQUIRED_FAIL: /dev/kvm inaccessible"; exit 77; }

echo "Downloading official $OS_NAME cloud image..."
curl -fL --retry 3 --retry-delay 2 -o "$IMAGE" "$OS_IMAGE_URL"
IMAGE_SHA256="$(sha256sum "$IMAGE" | awk '{print $1}')"
if [[ -n "${OS_IMAGE_SHA256:-}" ]]; then
  echo "$OS_IMAGE_SHA256  $IMAGE" | sha256sum -c -
fi
qemu-img info "$IMAGE" | tee "$ROOT/image-info.txt"
qemu-img resize "$IMAGE" 8G

ssh-keygen -q -t ed25519 -N "" -f "$KEY"
PUBKEY="$(cat "$KEY.pub")"
cat > user-data <<EOF
#cloud-config
hostname: matrixflow-${OS_NAME}-guest
users:
  - name: $OS_USER
    groups: [$OS_GROUP]
    shell: /bin/bash
    sudo: ALL=(ALL) NOPASSWD:ALL
    ssh_authorized_keys:
      - $PUBKEY
package_update: true
packages:
  - openssh-server
  - sysbench
  - gcc
  - make
  - python3
  - tar
runcmd:
  - [ sh, -c, "systemctl enable --now $OS_SERVICE" ]
  - [ sh, -c, "touch /var/tmp/matrixflow-cloud-init-ready" ]
EOF
cat > meta-data <<EOF
instance-id: matrixflow-${OS_NAME}-kvm-001
local-hostname: matrixflow-${OS_NAME}-guest
EOF
cloud-localds "$SEED" user-data meta-data

echo "Booting $OS_NAME with QEMU hardware KVM..."
sudo qemu-system-x86_64 \
  -accel kvm -cpu host -smp 2 -m 2048 \
  -machine q35 -drive "file=$IMAGE,if=virtio,format=qcow2,cache=none" \
  -drive "file=$SEED,if=virtio,format=raw,readonly=on" \
  -netdev user,id=net0,hostfwd=tcp:127.0.0.1:$PORT-:22 \
  -device virtio-net-pci,netdev=net0 -serial "file:$SERIAL" \
  -display none -monitor none -daemonize -pidfile "$PIDFILE"
sudo chown "$(id -u):$(id -g)" "$SERIAL"
chmod 0644 "$SERIAL"

SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=3 "$OS_USER@127.0.0.1")
ready=0
for _ in $(seq 1 240); do
  if "${SSH[@]}" "test -f /var/tmp/matrixflow-cloud-init-ready" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "MATRIXFLOW_OS_GUEST_BOOT_FAIL os=$OS_NAME"
  tail -n 120 "$SERIAL" || true
  exit 1
fi

{
  echo "MATRIXFLOW_OS_KVM_GUEST_PASS"
  echo "os=$OS_NAME image_sha256=$IMAGE_SHA256 backend=KVM acceleration=hardware architecture=x86_64 vcpus=2 ram_mib=2048 disk_gib=8"
  echo "--- guest OS and kernel ---"
  "${SSH[@]}" "cat /etc/os-release; uname -a; lscpu | grep -E 'Architecture|CPU(s):|Model name|Hypervisor vendor|Virtualization'"
  echo "--- guest toolchain ---"
  "${SSH[@]}" "gcc --version | head -n 1; sysbench --version"
  echo "--- guest CPU benchmark (2 threads, 10 seconds) ---"
  "${SSH[@]}" "sysbench cpu --threads=2 --time=10 --cpu-max-prime=20000 run"
  echo "--- guest memory benchmark (2 threads, 10 seconds) ---"
  "${SSH[@]}" "sysbench memory --threads=2 --time=10 --memory-block-size=1M --memory-total-size=64G run"
  echo "--- guest filesystem benchmark (virtio disk, 128 MiB test file) ---"
  "${SSH[@]}" "sysbench fileio --file-total-size=128M --file-test-mode=rndrw prepare && sysbench fileio --file-total-size=128M --file-test-mode=rndrw --time=10 --threads=2 run && sysbench fileio --file-total-size=128M --file-test-mode=rndrw cleanup"
  echo "--- host identity and CPU baseline ---"
  uname -a
  lscpu | grep -E 'Architecture|CPU(s):|Model name|Virtualization'
  sysbench cpu --threads=2 --time=10 --cpu-max-prime=20000 run
} | tee "$REPORT"

echo "--- MatrixFlow worker runtime qualification ---"
echo "--- MatrixFlow worker runtime qualification ---"
RUNTIME_ROOT="$ROOT/matrixflow-runtime"
RUNTIME_BUNDLE="$ROOT/matrixflow-runtime.tar.gz"
mkdir -p "$RUNTIME_ROOT"
tar -czf "$RUNTIME_BUNDLE" -C "${GITHUB_WORKSPACE:?GITHUB_WORKSPACE is required}" \
  experiments/hardware_pool experiments/cache_circuits/fp4_logic_fabric.c
scp -i "$KEY" -P "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  "$RUNTIME_BUNDLE" "$OS_USER@127.0.0.1:/tmp/matrixflow-runtime.tar.gz"
"${SSH[@]}" "mkdir -p /tmp/matrixflow-runtime && tar -xzf /tmp/matrixflow-runtime.tar.gz -C /tmp/matrixflow-runtime"
RUNTIME_REMOTE="/tmp/matrixflow-runtime/experiments/hardware_pool"
"${SSH[@]}" "cd '$RUNTIME_REMOTE' && PYTHONPATH='$RUNTIME_REMOTE' python3 -m unittest test_runtime test_compute_benchmarks -v"
"${SSH[@]}" "cd /tmp/matrixflow-runtime && gcc -O2 -std=c11 -Wall -Wextra -Werror experiments/cache_circuits/fp4_logic_fabric.c -o fp4_logic_fabric"
"${SSH[@]}" "cd /tmp/matrixflow-runtime && ./fp4_logic_fabric --target-ms 5 --repeats 3" > "$ROOT/fp4-native-report.jsonl"
python3 - "$ROOT/fp4-native-report.jsonl" <<'PY'
import json, sys
records = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.startswith("{")]
checks = [item for item in records if item.get("type") == "correctness"]
cpu = [item for item in records if item.get("type") == "cpu"]
bench = [item for item in records if item.get("type") == "bench"]
if len(checks) != 1 or checks[0].get("status") != "PASS":
    raise SystemExit("native FP4 exhaustive gate/ALU validation did not pass")
if len(cpu) != 1 or cpu[0].get("status") != "PASS":
    raise SystemExit("MF4-0 CPU validation did not pass")
if len(bench) != 12:
    raise SystemExit(f"expected 12 scalar/bitsliced benchmark records, got {len(bench)}")
by_size = {}
for item in bench:
    by_size.setdefault(item["logical_input_bytes"], {})[item["backend"]] = item["checksum"]
for size, backends in by_size.items():
    if len(backends) != 2 or len(set(backends.values())) != 1:
        raise SystemExit(f"scalar/bitsliced checksum mismatch at logical size {size}")
print("MATRIXFLOW_NATIVE_FP4_C_QUALIFICATION_PASS")
print("MATRIXFLOW_NATIVE_FP4_CHECKSUMS", json.dumps(by_size, sort_keys=True))
PY
echo "MATRIXFLOW_GUEST_RUNTIME_QUALIFICATION_PASS os=$OS_NAME"

echo "MATRIXFLOW_OS_KVM_BENCHMARK_COMPLETE os=$OS_NAME report=$REPORT"
