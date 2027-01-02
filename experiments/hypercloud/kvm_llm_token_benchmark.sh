#!/usr/bin/env bash
set -Eeuo pipefail
# MatrixFlow CPU-only KVM guest token-throughput qualification.

ROOT="${RUNNER_TEMP:-/tmp}/matrixflow-kvm-llm-bench"
mkdir -p "$ROOT"
IMAGE="$ROOT/debian-12-llm.qcow2"
SEED="$ROOT/seed.iso"
KEY="$ROOT/guest_key"
PIDFILE="$ROOT/qemu.pid"
SERIAL="$ROOT/serial.log"
REPORT="${GITHUB_WORKSPACE:-$PWD}/matrixflow-kvm-llm-token-report.txt"
PORT=2224
MODEL_URL="https://huggingface.co/bartowski/Qwen_Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
MODEL_NAME="Qwen3-4B-Q4_K_M.gguf"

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
command -v scp >/dev/null

for node in 0 1 2 3; do truncate -s 25G "$ROOT/ram$node.sparse"; done
{
  echo "MATRIXFLOW_KVM_LLM_BENCH_BEGIN"
  echo "host_cpu_count=$(nproc)"
  echo "host_mem_kib=$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
  echo "host_cpu_model=$(awk -F: '/model name/ {gsub(/^ /,\"\",$2); print $2; exit}' /proc/cpuinfo)"
  echo "qemu_version=$(qemu-system-x86_64 --version | head -n1)"
  echo "guest_target=64_vCPU_100_GiB_4_NUMA"
  echo "model=$MODEL_NAME"
  echo "model_url=$MODEL_URL"
  echo "model_quant=Q4_K_M"
  echo "inference_backend=llama.cpp_CPU_only"
} | tee "$REPORT"

echo "Preparing Debian 12 cloud guest..."
curl -fL --retry 3 -o "$IMAGE" https://cloud.debian.org/images/cloud/bookworm/latest/debian-12-generic-amd64.qcow2
qemu-img resize "$IMAGE" 12G
ssh-keygen -q -t ed25519 -N "" -f "$KEY"
PUBKEY="$(cat "$KEY.pub")"
cat > "$ROOT/user-data" <<EOF
#cloud-config
hostname: matrixflow-kvm-llm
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
instance-id: matrixflow-kvm-llm-bench-001
local-hostname: matrixflow-kvm-llm
EOF
cloud-localds "$SEED" "$ROOT/user-data" "$ROOT/meta-data"

echo "Starting Debian 12 KVM guest (64 vCPU / 100 GiB / 4 NUMA nodes)..."
sudo qemu-system-x86_64 \
  -accel kvm -cpu host -machine q35 \
  -smp 64,sockets=4,cores=16,threads=1 -m 100G \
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
SCP=(scp -i "$KEY" -P "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null)
ready=0
for _ in $(seq 1 180); do
  if "${SSH[@]}" "test -f /var/tmp/matrixflow-cloud-init-ready" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "GUEST_BOOT_FAIL"
  tail -n 120 "$SERIAL" || true
  exit 1
fi

echo "Installing CPU-only llama.cpp build dependencies in guest..."
"${SSH[@]}" "sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git cmake build-essential libcurl4-openssl-dev libssl-dev pkg-config libnuma-dev numactl curl ca-certificates"
"${SSH[@]}" "git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ~/llama.cpp && cd ~/llama.cpp && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_RPC=OFF -DGGML_OPENCL=OFF && cmake --build build --config Release -j4 --target llama-bench"

echo "Downloading Qwen3-4B Q4_K_M model inside guest..."
"${SSH[@]}" "mkdir -p ~/models && curl -fL --retry 3 '$MODEL_URL' -o ~/models/$MODEL_NAME && sha256sum ~/models/$MODEL_NAME"
"${SSH[@]}" "printf 'guest_online_cpus=%s\n' \"\$(getconf _NPROCESSORS_ONLN)\"; grep MemTotal /proc/meminfo; lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node'"

for threads in 1 2 4; do
  echo "Running llama-bench with $threads CPU threads (3 repetitions)..."
  "${SSH[@]}" "cd ~/llama.cpp && ./build/bin/llama-bench -m ~/models/$MODEL_NAME -p 512 -n 128 -t $threads -r 3 -o json" | tee -a "$REPORT"
done

{
  echo "guest_cpu_only_build=PASS"
  echo "guest_online_cpus=$("${SSH[@]}" 'getconf _NPROCESSORS_ONLN')"
  echo "guest_memtotal_kib=$("${SSH[@]}" "awk '/MemTotal/ {print \$2}' /proc/meminfo")"
  echo "MATRIXFLOW_KVM_LLM_BENCH_COMPLETE"
  echo "IMPORTANT: host has only $(nproc) schedulable CPUs and $(awk '/MemTotal/ {print $2}' /proc/meminfo) KiB physical RAM; 64 guest vCPUs are oversubscribed and sparse 100-GiB backing is not 100-GiB resident host RAM."
} | tee -a "$REPORT"
