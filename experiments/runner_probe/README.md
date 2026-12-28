# MatrixFlow GitHub Runner Hardware Probe

A read-only, short-duration inventory. It records the actual assigned OS image, CPU model and architecture, visible core counts, memory, cache details where exposed, storage, display/GPU devices, virtualization hints, network interfaces and native build tools.

The matrix probes seven standard GitHub-hosted labels: Ubuntu x64, Ubuntu ARM64, Ubuntu x64 slim, Windows x64, Windows ARM64, macOS ARM64 and macOS Intel x64.

A runner is counted as **verified available** only if its job starts and uploads an inventory artifact. A queued or unavailable label is not proof of availability. Guest-visible devices do not prove dedicated physical hardware, bare-metal access, RDMA or GPU capability unless the device is actually enumerated.

No compiler, SDK or package is installed. The probe runs only built-in OS inventory commands and Python.

## Runtime CPU feature detector

`matrixflow_cpu_features.h/.c` provides a small C API for runtime hardware detection. The standalone `cpu_feature_probe.c` emits JSON with two deliberately separate views:

- `hardware_features`: CPUID/HWCAP capabilities exposed by the processor.
- `usable_features`: capabilities that this process can safely dispatch without additional OS setup.

On x86, AVX/AVX2/FMA require OS-enabled XSTATE; AVX-512 additionally requires the full AVX-512 XSTATE mask. AMX is reported as hardware capability only and is deliberately not marked usable because Linux may require per-thread XSTATE permission before use. On Linux AArch64, the kernel HWCAP/HWCAP2 bits are used because they describe features available to user space.

Build on Linux with:

```sh
cc -O2 -std=c11 -Wall -Wextra -Werror matrixflow_cpu_features.c cpu_feature_probe.c -o cpu_feature_probe
./cpu_feature_probe > cpu-features.json
python validate_cpu_features.py cpu-features.json
```

Use `mf_cpu_usable()` before dispatching an architecture-specific kernel. `mf_cpu_has()` only answers whether the hardware advertises the raw feature and is not sufficient for safe dispatch. The main Linux x86-64/ARM64 workflow builds and validates this detector and saves a JSON artifact for each machine.
