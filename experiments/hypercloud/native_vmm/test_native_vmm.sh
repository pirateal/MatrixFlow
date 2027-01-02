#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make clean all test
if [[ -c /dev/kvm && -r /dev/kvm && -w /dev/kvm ]]; then
 set +e; output="$(./build/mf-vmm --run 2>&1)"; rc=$?; set -e
 if [[ $rc -eq 0 ]]; then grep -q MATRIXFLOW_NATIVE_KVM_GUEST_PASS <<<"$output"; echo "$output"
 elif [[ $rc -eq 77 ]]; then echo "KVM runtime skipped: device inaccessible"
 else echo "$output"; exit "$rc"; fi
else echo "KVM runtime skipped: /dev/kvm unavailable"; fi
echo MATRIXFLOW_NATIVE_VMM_QUALIFICATION_PASS
