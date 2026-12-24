# Pass 21 — Compact 16-bit 4D connection schedule

## Question

Can the Pass 20 speed benefit be retained with less schedule memory?

## Design

Pass 20 stores eight 32-bit neighbour indices and eight 8-bit coefficients per tile (40 bytes/tile after alignment). Pass 21 stores eight 16-bit neighbour indices and eight 8-bit coefficients (24 bytes/tile). The kernel otherwise performs the same weighted GF(16) bit-plane update and S-box as Pass 20.

The 16-bit index limit is explicit: at most 65,536 tiles. Larger grids fail clearly rather than silently truncating indices. The default 12^4 tile grid contains 20,736 tiles.

## Measurement

The same-process comparison checks exact final-state equality, warms through repeated median timings, and reports schedule construction time separately. It reports both schedule bytes and state bytes. The estimated reuse break-even is schedule_build_ms / (row_major_ms - compact_scheduled_ms), when the scheduled kernel is faster. This is a simple timing estimate, not an energy model.

## Results

Pending CI.
