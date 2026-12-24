# Pass 26 — Streaming the Background Trajectory

## Objective

Pass25 stored every background frame B_0 through B_T so the sparse deviation engine could compare each candidate tile with the next background frame. Pass26 removes that trajectory history: it advances the common background one step at a time and keeps only B_t and B_(t+1) resident.

## Streaming algorithm

At each iteration:
1. Compute the next common background frame using the normal full-lattice recurrence.
2. Build a sparse overlay index for the current deviation tiles.
3. Re-evaluate the changed-input source tiles and dependants of current deviations, reading each input from the current background plus the sparse overlay.
4. Retain only tile results that differ from the newly computed background frame.
5. Swap current and next background frames; discard the old frame.

At the end, apply the final sparse deviations to the final background frame. The result must match full perturbed recomputation byte-for-byte.

## Memory accounting

The common background history is reduced from (T+1) complete frames to two working frames. The bytes actually avoided are `(T+1-2) * frame_bytes`; the full trajectory size and retained two-frame size are reported separately. The implementation reports:
- one-frame and two-frame background payload;
- trajectory payload avoided by streaming;
- input buffer payload;
- peak deviation tile count;
- full recomputation and streaming sparse times.

This is not total memory usage: input buffers, sparse hash metadata, candidate queues, allocator overhead, and temporary allocations remain. The two background frames are still full lattice states.

## Important performance distinction

Streaming removes trajectory storage, not background computation. Every iteration still advances the complete common background. Sparse perturbed work is performed alongside it. The streaming path may therefore be slower than one full perturbed trajectory; its primary hypothesis is a much smaller background-history memory footprint.

## Verification

The test compiles the C++ implementation and checks exact output against full recomputation for multiple changed-input densities. GitHub Actions runs a 12×12×12×12 tile-grid benchmark (1,327,104 nodes), eight iterations, and changed-input densities 1, 8, 64, and 256.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_streaming_background_delta_4d.cpp -o fp4_streaming_background_delta_4d
for changed in 1 8 64 256; do
  ./fp4_streaming_background_delta_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --repeats 5
done
```


## Pass 26 GitHub Actions result

Run: https://github.com/actions/runs/51563147584

The full workflow completed successfully. All 27 repository tests passed, including exact streamed-vs-full comparisons for the Pass 26 test cases. The 12×12×12×12 benchmark (20,736 tiles, 1,327,104 nodes, eight iterations, five repeats) reported:

| Changed input tiles | Peak deviation tiles | Full recompute (ms) | Streaming sparse (ms) | Exact |
|---:|---:|---:|---:|:---:|
| 1 | 365 | 573.307 | 585.483 | yes |
| 8 | 2,613 | 572.452 | 660.191 | yes |
| 64 | 12,149 | 572.724 | 909.556 | yes |
| 256 | 20,733 | 578.292 | 1,129.775 | yes |

For this eight-iteration run, one background frame is 1,327,104 bytes. The full nine-frame trajectory is 11,943,936 bytes; the two resident frames are 2,654,208 bytes; the actual trajectory storage avoided is therefore **9,289,728 bytes**. Two input buffers add another 2,654,208 bytes. These are payload figures, not total process peak memory; sparse metadata, candidate storage, allocator overhead, and temporary allocations are not included.

The streaming implementation is slower in these measurements because it still computes the full common background and additionally performs sparse deviation propagation. Pass 26 validates a bounded two-frame background-history design and exactness, not a runtime win. The next optimisation should target sparse candidate/index overhead and should retain a full-recompute fallback when deviations become dense.
