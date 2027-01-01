# Hypercloud FP4 versus FP8 quick benchmark

The quick comparison is implemented in
`experiments/hardware_pool/fp4_fp8_quick_benchmark.py` and runs both jobs
through the existing SQLite-backed HardwarePool queue, task leases,
WorkerRuntime and result acceptance path.

It uses identical deterministic input symbols in the range 0..15. The FP4
kernel performs modulo-16 addition and packs two output cells into each byte.
The FP8 kernel stores one output cell per byte and retains the addition carry.
The controller independently recomputes both outputs and checks the wrap
accounting.

This is a MatrixFlow 4-bit packed-symbol versus 8-bit byte-cell benchmark. It
is **not** a comparison of IEEE FP4 E2M1 against IEEE FP8 E4M3/E5M2. Those
floating-point formats require an explicit encoding, rounding and exceptional
value policy before their numeric accuracy and throughput can be compared.

Default run size is 1,048,576 cells. The report includes per-kernel time,
logical cells/second, output bytes, SHA-256, wrap/carry count, accepted lease
attempts and the two-to-one representation-size ratio. The benchmark runs on
both Ubuntu x86-64 and ARM64 in the Hypercloud foundation workflow.
