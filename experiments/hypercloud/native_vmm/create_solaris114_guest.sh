#!/usr/bin/env bash
# Create one Oracle Solaris 11.4 guest on the MatrixFlow libvirt/KVM host.
# The ISO must be obtained separately from Oracle Software Delivery Cloud.
set -Eeuo pipefail

VM_NAME="${VM_NAME:-mf-solaris114-01}"
SOLARIS_ISO="${SOLARIS_ISO:-}"
VM_MEMORY_MIB="${VM_MEMORY_MIB:-4096}"
VM_VCPUS="${VM_VCPUS:-2}"
VM_DISK_GIB="${VM_DISK_GIB:-48}"
VM_DIR="${VM_DIR:-/var/lib/libvirt/images}"
NETWORK_NAME="${NETWORK_NAME:-matrixflow-lab}"
MACHINE_TYPE="${MACHINE_TYPE:-pc-i440fx-4.2}"

fail() { echo "MATRIXFLOW_SOLARIS_KVM_PREFLIGHT_FAIL: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || fail "missing command: $1"; }

[[ -n "$SOLARIS_ISO" ]] || fail "set SOLARIS_ISO to the locally available Oracle Solaris 11.4 installation ISO"
[[ -f "$SOLARIS_ISO" && -r "$SOLARIS_ISO" ]] || fail "ISO is not readable: $SOLARIS_ISO"
[[ "$VM_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || fail "invalid VM_NAME"
[[ "$VM_VCPUS" =~ ^[0-9]+$ ]] && (( VM_VCPUS >= 2 )) || fail "Solaris KVM guest requires at least 2 vCPUs"
[[ "$VM_MEMORY_MIB" =~ ^[0-9]+$ ]] && (( VM_MEMORY_MIB >= 4096 )) || fail "use at least 4096 MiB RAM"
[[ "$VM_DISK_GIB" =~ ^[0-9]+$ ]] && (( VM_DISK_GIB >= 32 )) || fail "use at least 32 GiB disk"

for cmd in virsh virt-install qemu-system-x86_64 qemu-img; do need "$cmd"; done
[[ -c /dev/kvm ]] || fail "/dev/kvm is missing; this host is not exposing KVM"
[[ -r /dev/kvm && -w /dev/kvm ]] || fail "/dev/kvm is not readable/writable by this account (try authorised sudo access)"

qemu-system-x86_64 -machine help | grep -Fq "$MACHINE_TYPE" ||
  fail "QEMU does not advertise machine type $MACHINE_TYPE; inspect: qemu-system-x86_64 -machine help"

if virsh dominfo "$VM_NAME" >/dev/null 2>&1; then
  fail "domain $VM_NAME already exists; refusing to overwrite it"
fi

mkdir -p "$VM_DIR"
DISK_PATH="$VM_DIR/$VM_NAME.qcow2"
[[ ! -e "$DISK_PATH" ]] || fail "disk already exists: $DISK_PATH (refusing to overwrite)"

# A private shared L2 segment lets all MatrixFlow guests communicate directly.
# NAT is only for outbound access; no inbound host port is opened.
if ! virsh net-info "$NETWORK_NAME" >/dev/null 2>&1; then
  NET_XML="$(mktemp)"
  trap 'rm -f "${NET_XML:-}"' EXIT
  cat > "$NET_XML" <<EOF
<network>
  <name>$NETWORK_NAME</name>
  <forward mode='nat'/>
  <bridge name='virbr-mflow' stp='on' delay='0'/>
  <ip address='10.77.0.1' netmask='255.255.255.0'>
    <dhcp><range start='10.77.0.100' end='10.77.0.199'/></dhcp>
  </ip>
</network>
EOF
  virsh net-define "$NET_XML"
fi
virsh net-autostart "$NETWORK_NAME" >/dev/null
if ! virsh net-info "$NETWORK_NAME" | grep -q 'Active:.*yes'; then
  virsh net-start "$NETWORK_NAME"
fi

echo "MATRIXFLOW_SOLARIS_KVM_HOST_PREFLIGHT_PASS"
echo "host=$(hostname) qemu=$(qemu-system-x86_64 --version | head -n1)"
echo "guest=$VM_NAME vcpus=$VM_VCPUS memory_mib=$VM_MEMORY_MIB disk_gib=$VM_DISK_GIB machine=$MACHINE_TYPE network=$NETWORK_NAME"
echo "Creating sparse qcow2 disk..."
qemu-img create -f qcow2 "$DISK_PATH" "${VM_DISK_GIB}G"

# Oracle's KVM guidance specifies >=2 cores and pc-i440fx-4.2.
# VirtIO is appropriate for Solaris 11.4 SRU 33 and later.
if ! virt-install \
  --name "$VM_NAME" \
  --virt-type kvm \
  --machine "$MACHINE_TYPE" \
  --memory "$VM_MEMORY_MIB" \
  --vcpus "$VM_VCPUS" \
  --cpu host-model \
  --os-variant generic \
  --disk "path=$DISK_PATH,format=qcow2,bus=virtio,cache=none" \
  --network "network=$NETWORK_NAME,model=virtio" \
  --cdrom "$SOLARIS_ISO" \
  --graphics "vnc,listen=127.0.0.1" \
  --console pty,target.type=serial \
  --noautoconsole
then
  echo "VM definition failed; disk retained at $DISK_PATH for inspection." >&2
  exit 1
fi

echo "MATRIXFLOW_SOLARIS_KVM_DOMAIN_CREATED"
echo "domain=$VM_NAME"
echo "disk=$DISK_PATH"
echo "network=$NETWORK_NAME subnet=10.77.0.0/24"
echo "Connect using virt-manager over SSH, or tunnel the VM's local VNC port."
echo "Inspect: virsh dominfo $VM_NAME; virsh domifaddr $VM_NAME; virsh console $VM_NAME"
echo "After installation, confirm Solaris 11.4 SRU 33+ before relying on VirtIO."
