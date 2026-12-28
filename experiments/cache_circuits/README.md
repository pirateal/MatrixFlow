# MatrixFlow cache-resident circuit pilot

This experiment turns the existing cache working-set and FP4 work into a small set of reusable circuit workloads. It does **not** assume that cache is an FPGA or that cache-resident logic executes independently of the CPU.

## Circuits
- FP4 ALU: exhaustive 16x16 truth table, lookup path versus scalar reference.
- Video: RGB-to-YUV contribution tables versus scalar arithmetic, with repeatable 640x360 frames.
- Audio: eight-tap FIR product tables versus scalar multiply-accumulate.

Each run records wall time, process CPU time, operations/s, CPU-time-normalized throughput and a checksum. Matching checksums are required before performance comparisons are accepted.

## Runner protocol
The workflow records CPU model, guest-visible cache hierarchy and virtualization details, then compiles and runs the circuits. It also runs the existing cache working-set benchmark. A runner's cache size is reported as observed metadata; no profile is claimed to be resident merely because it is smaller than the reported cache.

## Interpretation
The lookup-table versions are software circuits executed by CPU instructions. The experiment tests whether a MatrixFlow circuit representation can improve locality and throughput, not clockless or CPU-independent execution. Hardware counters are optional and may be unavailable inside hosted VMs. Results must distinguish wall throughput from CPU-time throughput, and report exact runner/cache metadata.
