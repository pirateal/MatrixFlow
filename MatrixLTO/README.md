# MatrixFlow MatrixLTO Storage Engine

MatrixLTO is an experimental, software-defined tape-storage model in which a
2D NumPy byte matrix is the storage medium. The matrix is exposed as fixed-size
logical tape blocks and accessed through a tape-head controller.

**Scope:** this is a virtual storage controller and research prototype. It is
not a physical LTO drive, does not implement the LTO protocol, and does not
claim magnetic-tape compatibility.

## Current implementation

- Configurable 2D matrix geometry and logical block size.
- Sequential block writes/reads, seek, rewind, load and unload.
- Explicit capacity, end-of-data and unloaded-device errors.
- Per-block SHA-256 integrity checks.
- Atomic save/load of a portable MatrixLTO image.
- CPU-only test suite; no CUDA or GPU is required.

## Quick start

~~~bash
python -m pip install numpy
python - <<'PY'
from MatrixLTO.lto_controller import MatrixLTOTape

tape = MatrixLTOTape(rows=64, columns=64, block_size=256)
tape.load()
tape.write(b"MatrixFlow storage experiment")
tape.rewind()
print(tape.read(1))
tape.save_image("demo.mflto")
PY
~~~

Run tests:

~~~bash
python -m pip install pytest
python -m pytest -q MatrixLTO/tests
~~~

## Matrix addressing

The matrix is flattened in row-major order. Logical block b occupies the byte
interval [b * block_size, (b + 1) * block_size). This makes the mapping
explicit and testable while preserving the 2D matrix as the backing medium.

## CPU validation

GitHub Actions runs on an Ubuntu hosted CPU runner. It reports the CPU,
installs NumPy and pytest, runs the correctness suite, and executes the
controller demonstration. The workflow is intentionally independent of CUDA.

## Next research stages

1. Add throughput/latency benchmarks against a bytearray and ordinary file I/O.
2. Explore row/stripe layouts, multi-plane metadata, and matrix-based parity.
3. Test larger media geometries and sequential versus random access.
4. Only retain optimisations that preserve exact data and improve measured
   throughput, latency, memory use, or integrity.

## License

MIT (see repository license).
