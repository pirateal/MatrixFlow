# MatrixFlow KVM Resource Scaling Qualification

**Branch:** matrixflow-kvm-resource-scaling-v1  
**Base:** matrixflow-kvm-resource-capacity-v1  
**Main:** untouched; no PR or merge created.

## Objective

Extend the successful single-guest 8-vCPU / 8-GiB boot test into a controlled 4-, 8-, 12- and 16-vCPU comparison. Each profile uses one Ubuntu 24.04 KVM guest with 8 GiB configured RAM. Matrix jobs run sequentially on fresh Ubuntu 24.04 hosted runners to avoid intentionally running four stress tests at once.

## What is measured

For every profile, the workflow records:

1. Physical runner CPU inventory, visible logical CPU count, cgroup CPU quota, host memory and cgroup memory limit.
2. Guest CPU topology, detected CPU count and memory inventory.
3. A CPU saturation test with one independent CPU-bound process per configured guest vCPU. It records wall time, summed process CPU time and the derived effective host cores used (aggregate process CPU seconds divided by wall seconds).
4. A 1-GiB /dev/shm write and read test, reporting MiB/s. This is a guest tmpfs throughput indicator, not a direct DRAM bandwidth measurement.
5. QEMU serial boot output as a workflow artifact.

The host-core estimate is the key oversubscription indicator. A guest configured with 16 vCPUs may still consume only about four host cores if the hosted runner is limited to four. It is not evidence of 16 dedicated physical cores.

## Resource safety and scope

- Guest RAM is held at 8 GiB for all four profiles.
- Profiles run sequentially (max-parallel: 1), not concurrently.
- The earlier 8-vCPU test showed that the host can boot an 8-GiB guest and touch 4 GiB in the guest. This scaling test avoids an additional multi-GiB Python allocation.
- The 24-GiB qcow2 disk is thin-provisioned; it is not a 24-GiB RAM allocation.
- No GPU or CUDA is used.
- QEMU is configured for KVM acceleration and the workflow explicitly fixes /dev/kvm permissions before launching the guest.

## Acceptance criteria

A profile passes only if the guest boots, detects at least the configured vCPU count, completes exactly that many CPU workers, and completes the 1-GiB tmpfs read/write test. A workflow-level success across all four matrix entries means all four guest configurations passed their boot and workload checks. Performance conclusions must still be drawn from the recorded host quotas and measured effective core usage.

## Results

Pending execution. Append the run ID, host inventory, guest-detected resources, effective host cores used, CPU workload wall time, and tmpfs read/write throughput for each profile after the workflow completes. Do not infer physical core scaling from guest vCPU count alone.
