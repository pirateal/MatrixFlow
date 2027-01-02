#!/usr/bin/env bash
set -Eeuo pipefail

: "${OS_NAME:?OS_NAME is required}"
: "${OS_FAMILY:?OS_FAMILY is required}"
: "${OS_IMAGE_URL:?OS_IMAGE_URL is required}"
: "${OS_USER:?OS_USER is required}"

ROOT="${RUNNER_TEMP:-/tmp}/matrixflow-${OS_NAME}"
mkdir -p "$ROOT"
cd "$ROOT"
ARCHIVE="$ROOT/os-image.archive"
IMAGE="$ROOT/guest-image.qcow2"
SEED="$ROOT/seed.iso"
KEY="$ROOT/guest_key"
PIDFILE="$ROOT/qemu.pid"
SERIAL="$ROOT/serial.log"
REPORT="${GITHUB_WORKSPACE:-$ROOT}/matrixflow-${OS_NAME}-report.txt"
PORT=2222
MAC="52:54:00:12:34:56"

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

for cmd in qemu-system-x86_64 qemu-img cloud-localds ssh scp tar curl; do
  command -v "$cmd" >/dev/null
done
[[ -c /dev/kvm ]] || { echo "MATRIXFLOW_KVM_REQUIRED_FAIL: /dev/kvm absent"; exit 77; }
sudo test -r /dev/kvm && sudo test -w /dev/kvm || { echo "MATRIXFLOW_KVM_REQUIRED_FAIL: /dev/kvm inaccessible"; exit 77; }

echo "Downloading official $OS_NAME image..."
curl -fL --retry 3 --retry-delay 2 -o "$ARCHIVE" "$OS_IMAGE_URL"

case "$OS_FAMILY" in
  freebsd)
    : "${OS_CHECKSUM_URL:?OS_CHECKSUM_URL is required}"
    CHECKSUM_FILE="$ROOT/CHECKSUM.SHA256"
    curl -fL --retry 3 -o "$CHECKSUM_FILE" "$OS_CHECKSUM_URL"
    BASENAME="$(basename "$OS_IMAGE_URL")"
    EXPECTED="$(grep -F "($BASENAME) = " "$CHECKSUM_FILE" | head -n1 | sed -E 's/^.* = //')"
    if [[ -z "$EXPECTED" ]]; then EXPECTED="$(grep -F "$BASENAME" "$CHECKSUM_FILE" | head -n1 | awk '{print $1}')"; fi
    [[ "$EXPECTED" =~ ^[0-9a-fA-F]{64}$ ]] || { echo "FreeBSD checksum entry not found for $BASENAME"; grep -F 'BASIC-CLOUDINIT' "$CHECKSUM_FILE" || true; exit 1; }
    echo "$EXPECTED  $ARCHIVE" | sha256sum -c -
    xz -dc "$ARCHIVE" > "$IMAGE"
    ;;
  illumos)
    : "${OS_IMAGE_SHA256:?OS_IMAGE_SHA256 is required}"
    echo "$OS_IMAGE_SHA256  $ARCHIVE" | sha256sum -c -
    zstd -dc "$ARCHIVE" -o "$ROOT/guest-image.raw"
    qemu-img convert -f raw -O qcow2 "$ROOT/guest-image.raw" "$IMAGE"
    ;;
  *)
    echo "Unsupported OS_FAMILY=$OS_FAMILY"
    exit 2
    ;;
esac

qemu-img info "$IMAGE" | tee "$ROOT/image-info.txt"
qemu-img resize "$IMAGE" +4G
ssh-keygen -q -t ed25519 -N "" -f "$KEY"
PUBKEY="$(cat "$KEY.pub")"

cat > meta-data <<EOF
instance-id: matrixflow-$OS_NAME-kvm-001
local-hostname: matrixflow-$OS_NAME
EOF

if [[ "$OS_FAMILY" == "freebsd" ]]; then
  cat > user-data <<EOF
#cloud-config
users:
  - default
ssh_authorized_keys:
  - $PUBKEY
ssh_pwauth: false
network:
  ethernets:
    vtnet0:
      dhcp4: true
runcmd:
  - [ sh, -c, "touch /var/tmp/matrixflow-cloud-init-ready" ]
EOF
  cloud-localds "$SEED" user-data meta-data
else
  cat > user-data <<EOF
#cloud-config
users:
  - name: root
    ssh_authorized_keys:
      - $PUBKEY
EOF
  cat > network-config <<EOF
network:
  version: 1
  config:
    - type: physical
      name: net0
      mac_address: "$MAC"
      subnets:
        - type: dhcp4
    - type: nameserver
      address: [1.1.1.1]
      search: []
EOF
  cloud-localds --network-config=network-config "$SEED" user-data meta-data
fi

echo "Booting $OS_NAME using hardware KVM..."
sudo qemu-system-x86_64 \
  -accel kvm -cpu host -smp 2 -m 3072 \
  -machine q35 -drive "file=$IMAGE,if=virtio,format=qcow2,cache=none" \
  -drive "file=$SEED,if=virtio,format=raw,readonly=on" \
  -netdev user,id=net0,hostfwd=tcp:127.0.0.1:$PORT-:22 \
  -device virtio-net-pci,netdev=net0,mac="$MAC" \
  -serial "file:$SERIAL" -display none -monitor none -daemonize -pidfile "$PIDFILE"
sudo chown "$(id -u):$(id -g)" "$SERIAL"
chmod 0644 "$SERIAL"

SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=3 "$OS_USER@127.0.0.1")
ready=0
for _ in $(seq 1 300); do
  if "${SSH[@]}" "uname -a" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "MATRIXFLOW_OS_GUEST_BOOT_FAIL os=$OS_NAME"
  tail -n 160 "$SERIAL" || true
  exit 1
fi

{
  echo "MATRIXFLOW_OS_KVM_GUEST_PASS"
  echo "os=$OS_NAME family=$OS_FAMILY backend=KVM acceleration=hardware architecture=x86_64 vcpus=2 ram_mib=3072"
  echo "--- guest identity ---"
  "${SSH[@]}" "uname -a; (cat /etc/release 2>/dev/null || true); (freebsd-version -kru 2>/dev/null || true)"
  echo "--- MatrixFlow guest prerequisites ---"
  if [[ "$OS_FAMILY" == "freebsd" ]]; then
    "${SSH[@]}" "command -v python3 >/dev/null 2>&1 || sudo pkg install -y python3"
  else
    "${SSH[@]}" "command -v python3 >/dev/null 2>&1 || pkg install -y runtime/python-311"
  fi
  "${SSH[@]}" "python3 --version"
} | tee "$REPORT"

RUNTIME_BUNDLE="$ROOT/matrixflow-runtime.tar.gz"
tar -czf "$RUNTIME_BUNDLE" -C "${GITHUB_WORKSPACE:?GITHUB_WORKSPACE is required}" \
  experiments/hardware_pool experiments/cache_circuits/fp4_logic_fabric.c
scp -i "$KEY" -P "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  "$RUNTIME_BUNDLE" "$OS_USER@127.0.0.1:/tmp/matrixflow-runtime.tar.gz"
"${SSH[@]}" "mkdir -p /tmp/matrixflow-runtime && tar -xzf /tmp/matrixflow-runtime.tar.gz -C /tmp/matrixflow-runtime"
RUNTIME_REMOTE="/tmp/matrixflow-runtime/experiments/hardware_pool"
"${SSH[@]}" "cd '$RUNTIME_REMOTE' && PYTHONPATH='$RUNTIME_REMOTE' python3 -m unittest test_runtime test_compute_benchmarks -v" 2>&1 | tee "$ROOT/runtime-tests.log"

CC_PATH="$("${SSH[@]}" "command -v gcc || command -v clang || command -v cc" | tr -d '\r' | tail -n1)"
if [[ -n "$CC_PATH" ]]; then
  "${SSH[@]}" "cd /tmp/matrixflow-runtime && '$CC_PATH' -O2 -std=c11 -Wall -Wextra -Werror experiments/cache_circuits/fp4_logic_fabric.c -o fp4_logic_fabric"
  "${SSH[@]}" "cd /tmp/matrixflow-runtime && ./fp4_logic_fabric --target-ms 5 --repeats 3" > "$ROOT/fp4-native-report.jsonl"
  python3 - "$ROOT/fp4-native-report.jsonl" <<'PY'
import json,sys
records=[json.loads(line) for line in open(sys.argv[1],encoding="utf-8") if line.startswith("{")]
checks=[x for x in records if x.get("type")=="correctness"]
cpu=[x for x in records if x.get("type")=="cpu"]
bench=[x for x in records if x.get("type")=="bench"]
if len(checks)!=1 or checks[0].get("status")!="PASS": raise SystemExit("FP4 gate/ALU correctness failed")
if len(cpu)!=1 or cpu[0].get("status")!="PASS": raise SystemExit("MF4-0 CPU correctness failed")
if len(bench)!=12: raise SystemExit(f"expected 12 benchmark records, got {len(bench)}")
by_size={}
for item in bench: by_size.setdefault(item["logical_input_bytes"],{})[item["backend"]]=item["checksum"]
if not all(len(v)==2 and len(set(v.values()))==1 for v in by_size.values()): raise SystemExit("scalar/bit-sliced checksums differ")
print("MATRIXFLOW_NATIVE_FP4_C_QUALIFICATION_PASS")
print("MATRIXFLOW_NATIVE_FP4_CHECKSUMS",json.dumps(by_size,sort_keys=True))
PY
else
  echo "MATRIXFLOW_NATIVE_FP4_C_COMPILER_UNAVAILABLE os=$OS_NAME"
fi

echo "MATRIXFLOW_GUEST_RUNTIME_QUALIFICATION_PASS os=$OS_NAME"
echo "MATRIXFLOW_OS_KVM_BENCHMARK_COMPLETE os=$OS_NAME report=$REPORT"
