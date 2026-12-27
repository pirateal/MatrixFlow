# MatrixFlow Single-Runner Compute Lab

A deliberately small, reproducible GitHub Actions experiment that measures one hosted Linux runner and validates three computation paths.

## Experiments

- **Runner inventory:** kernel/platform, logical CPU count, CPU model/cache details, memory, filesystem capacity and cache topology where exposed.
- **FP4 symbol transport:** pack two unsigned 4-bit symbols into each byte, unpack them, and verify byte-for-byte equality with SHA-256 hashes.
- **Z16 lattice multiplication:** compute a 256×256 matrix product over the ring Z/16Z using 32-wide tiles, then compare it with a direct reference result.
- **Dense FP32 baseline:** time a 768×768 NumPy matrix multiplication and report achieved GFLOP/s.
- **GF(2) primitive:** exercise a vectorized XOR plane.

## Run

The workflow runs on pushes to `matrixflow-single-runner-lab-20261227` and can also be started manually from the Actions tab. It uploads `report.json` and `report.md` as the `matrixflow-single-runner-lab` artifact.

## Measurement discipline

This is a baseline and correctness experiment, not a claim of accelerator-grade speedup. GitHub-hosted runner hardware can change between runs. FP4 here is exact packing of 4-bit symbols; it does not imply arbitrary floating-point values can be represented losslessly in four bits. The Z16 calculation is an exact modular-arithmetic test, not a replacement for floating-point neural-network inference.
