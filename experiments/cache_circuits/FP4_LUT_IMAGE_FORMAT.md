# MatrixFlow FP4 logic image format

Each tile uses a two-input truth table with 16 × 16 = 256 possible input
pairs. Each output is FP4 (4 bits), so one complete programmable function
requires 1,024 bits = 128 bytes.

The image packer writes two outputs per byte: the even-numbered entry occupies
the low nibble and the odd-numbered entry occupies the high nibble. The entry
address is `(A << 4) | B`, where A and B are unsigned FP4 values. Each table
is aligned to the requested boundary (64 bytes by default).

For a 32×32 fabric:
- 1,024 tiles
- 128 bytes per tile
- 131,072 bytes (128 KiB) of truth-table image, before optional padding
- Every tile gets its own operation image selected from the operation pattern.

An optional `--memhex` output emits one two-digit hexadecimal byte per line,
ready for SystemVerilog `$readmemh` initialization. This representation is
byte-identical to the binary image and is useful for RTL simulation.

The JSON manifest records tile coordinates, operation name, byte offset,
table length, per-table SHA-256, packed-image SHA-256 and a 1,024-bit
SystemVerilog parameter literal for each table.

## Example

```bash
python experiments/cache_circuits/fp4_lut_image.py --self-test \
  --rows 32 --cols 32 \
  --ops nonlinear xor_product add mul xor sub \
  --alignment 64 \
  --output build/fp4_logic_image.bin \
  --manifest build/fp4_logic_image.json
```

The six built-in table functions are examples. The pack/unpack API accepts any
256-entry list of values 0–15, so externally generated MatrixFlow functions can
be added without changing the binary format.

## Hardware interpretation

The image is a configuration payload, not an SRAM macro. A custom tile could
load each 128-byte table into a local SRAM bank and use asynchronous address
selection to produce the FP4 result. A generic FPGA/ASIC synthesis of the
parameterized LUT may instead produce mux or Boolean logic. Physical SRAM
mapping, write protocol, read latency, area, energy and hazard-free timing
remain separate design tasks.
