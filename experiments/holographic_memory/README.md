# MatrixFlow Holographic Matrix Memory (HMM) Lab

Status: experimental CPU/cache prototype, not a physical holographic medium and not yet a general-purpose memory backend.

**Runner evidence:** [x86-64 + ARM64 results, including recall, compression and RTL validation](../../docs/hardware/MATRIXFLOW_HOLOGRAPHIC_MEMORY_RESULTS_2026-12-30.md) · [GitHub Actions run 52551035052](https://github.com/pirateal/MatrixFlow/actions/runs/52551035052).

This experiment joins three MatrixFlow ideas: multidimensional logical addressing, FP4/LUT-defined logic, and cache-aware execution.

## Architecture

1. **4D logical addressing.** A sparse memory lattice uses [bank][plane][row][column], with eight positions per axis (4,096 logical cells). Only written cells receive payload storage.
2. **Associative, holographic-style recall.** Each key generates a deterministic 4D bipolar codeword. Its 12-bit destination slot is bound into twelve 4D value planes and superimposed into one trace. A read cue correlates the key codeword against that trace and decodes a candidate slot. This vector-symbolic associative-memory experiment trades per-item index storage for cross-talk as more records are superimposed.
3. **Exact payload tier.** Pages are compressed independently with zlib and packed into a dense blob. The candidate slot is checked against an exact 64-bit tag. A wrong candidate falls back to an exact scan. The page is decompressed and CRC-checked before acceptance.

~~~text
      key / partial cue
             |
             v
   4D codeword generator
             |
             v
  12 x (8 x 8 x 8 x 8) trace
   correlation / sign decoder
             |
       candidate slot
             v
  exact FP4-LUT tag read head  <--- synthesizable SystemVerilog
             |
       verified 4D cell
             |
             v
    compressed page directory
             |
        zlib decode + CRC
             |
       exact recovered bytes
~~~

The associative trace has twelve signed 16-bit value planes over 8^4 = 4,096 features, or **98,304 bytes**. Each record adds its bipolar key codeword (or its inverse) to each bit plane according to the corresponding bit in its 12-bit slot. A read cue regenerates the same code and uses each correlation score's sign to estimate the slot.

The payload lattice is a separate sparse 4D array with the same 4,096 logical addresses. Every stored byte remains exact. Interpreting a byte as two four-bit nibbles preserves its information; nibble representation alone is not claimed as compression.

## FPGA-style logic description

The file matrixflow_holo_read_head.sv is a **clock-free, combinational, synthesizable** tag-validation and selection circuit. It composes the four-bit LUT2 descriptor 0x9 (XNOR/equality) over each tag bit, compares eight ways in parallel, selects the first matching data word, and reports duplicate-tag ambiguity. Its testbench exercises all sixteen LUT2 descriptors plus empty, unique-hit and duplicate-hit cases.

This is an RTL circuit specification, not a claim of a generated FPGA bitstream, physical timing closure, or hardware execution. The runner simulates it with Icarus Verilog. The C experiment executes on the ordinary CPU.

## Runner experiment

The workflow runs on Ubuntu x86-64 and Ubuntu ARM64. It tests 16, 64, 256 and 512 records, each containing a 4 KiB page. Each profile uses two datasets:

- structured: repeated 128-byte matrix patterns with a record-specific seed;
- random: deterministic high-entropy pages that should resist compression.

Reports include the logical 4D capacity, active payload bytes, trace and metadata footprints, zlib-compressed size, compression ratio, associative candidate hits, exact-scan fallbacks, page recovery count, aggregate checksum, cue lookup latency, linear exact-lookup latency, and decompression-plus-CRC latency.

The runner inventory uses MatrixFlow's existing experiments/runner_probe/probe.py. Cache sizes are guest-visible information, not a cache reservation or proof that every byte stayed resident.

## Run locally

~~~bash
cc -O3 -std=c11 -Wall -Wextra -Werror \
  experiments/holographic_memory/matrixflow_holo_memory.c -lz -o matrixflow_holo_memory
./matrixflow_holo_memory --max-records 512 --page-bytes 4096 --repeats 3 > holo-report.json
python experiments/holographic_memory/validate_report.py holo-report.json

iverilog -g2012 -s tb_matrixflow_holo_read_head -o holo-read-head.vvp \
  experiments/holographic_memory/matrixflow_holo_read_head.sv
vvp holo-read-head.vvp
~~~

## What this can and cannot show

- It can measure associative recall and cross-talk as more keys are superimposed, verify that exact fallback preserves data, quantify data-dependent compression, and compare read/decode costs on two CPU architectures.
- A 4D logical address space does **not** create extra physical memory. Only the stored compressed pages and index structures consume physical bytes.
- The associative trace is an approximate index, not lossless payload storage. The exact tag and fallback path protect correctness.
- Compression is data-dependent. Structured pages should compress; random pages should not. Ratios are measured against original input bytes, not inferred from tensor dimensions.
- The trace currently costs 96 KiB and its software correlation is computationally expensive. This is an exploratory associative design, not yet a smaller or faster replacement for a conventional hash table.
- The CPU uses its normal cache hierarchy automatically. Cache capacity is not directly addressable storage and is neither persistent nor exclusively owned by this process.
- “Holographic” describes the distributed, superposed associative representation. This is not optical holography.

## Next experiments

1. Sweep code dimensions and value precision; plot recall/cross-talk against record load.
2. Add FP4 page descriptors and a real 4D tile transpose; compare the layout with linear page order.
3. Add a bounded hot-cache policy and measure eviction/reload rather than assuming cache persistence.
4. Synthesize the RTL with Yosys and report logic-cell estimates separately from CPU timings.
