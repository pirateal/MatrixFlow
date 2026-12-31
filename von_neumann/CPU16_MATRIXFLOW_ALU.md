# 16-bit MatrixFlow ALU topology experiments

## Purpose

This experiment compares four functionally equivalent 16-bit ALU implementations. The goal is to test whether deliberately structured carry networks offer useful hardware trade-offs, not to assume that a lattice representation is inherently faster or smaller.

## Implementations

- **Layout 0 — native reference:** conventional 17-bit RTL addition.
- **Layout 1 — 4×4 grouped carry lattice:** sixteen bit positions are partitioned into four groups. Each group computes local generate and propagate terms; group carries are expanded with lookahead equations.
- **Layout 2 — 16-bit Kogge–Stone-style parallel-prefix lattice:** each bit starts with P[i] = A[i] XOR B[i] and G[i] = A[i] AND B[i]. Four prefix stages combine ranges of 1, 2, 4 and 8 bits using (G_hi,P_hi) o (G_lo,P_lo) = (G_hi OR P_hi*G_lo, P_hi*P_lo). The final prefix generate terms supply carry-ins to the sum plane.

- **Layout 3 — 16-bit Brent–Kung group-prefix lattice:** four 4-bit arithmetic lanes are summarized by group propagate/generate pairs. An up-sweep builds larger summaries and a down-sweep fills intermediate prefixes. This uses fewer prefix nodes than a dense Kogge–Stone network at the cost of additional logical stages.

The two prefix candidates are architectural alternatives, not claims of superior physical implementation.

## Verification

The testbench checks directed carry boundaries, every individual bit position, and 50,000 deterministic randomized operations across ADD, XOR, AND and OR. All four designs are compared against an independently calculated expected result and carry.

## Synthesis interpretation

The workflow runs Yosys generic statistics before and after techmap lowering. Lowered generic-cell counts are useful for a first structural comparison, but they are not standard-cell area, routed wire cost, maximum frequency, power or energy. A fair physical comparison needs a target library or FPGA device, timing constraints and placement/routing.

## Hypotheses to test

- The 4×4 grouping may trade extra local logic for shorter carry dependency chains.
- The full prefix candidate may reduce logical carry depth at the cost of more nodes and wiring.
- Neither claim is accepted until synthesis and timing measurements support it.

No implementation here is clockless. The CPU remains synchronous; these ALUs are combinational datapaths between clocked state elements.


### Four-way comparison after Brent–Kung was added

GitHub Actions run [#189](https://github.com/pirateal/MatrixFlow/actions/runs/51569171019) passed on commit `ecc0a9c6f0eb5d5afbfe69e766f232e8ce4a19bc`. The testbench matched all four ALUs on directed cases and 50,000 deterministic randomized cases; the integrated CPU test also verified all eight register-file/ALU combinations against the same program.

Yosys 0.52 `proc; flatten; opt; stat` results before techmap:

| Layout | Description | Generic cells | Wire bits |
|---|---|---:|---:|
| 0 | Native arithmetic reference | 205 | 249 |
| 1 | 4×4 grouped carry lattice | 208 | 317 |
| 2 | Kogge–Stone-style prefix | 274 | 358 |
| 3 | Brent–Kung group-prefix | 244 | 548 |

The native reference remains smallest in this pre-techmap view. Brent–Kung uses 30 fewer cells than Kogge–Stone, but has 190 more reported wire bits. The 4×4 lattice is close to native in cell count (+3), with 68 more wire bits.

The workflow also runs `techmap; opt; stat`; those lowered counts are a separate representation and should not be conflated with pre-techmap generic cells or physical area. No timing-constrained technology mapping or place-and-route has been performed yet, so these results do not identify a fastest implementation.


## ABC mapped-gate experiment

The workflow now applies the same Yosys lowering and ABC `cmos2` mapping pass to each of the four 16-bit ALUs, then records the mapped generic gate statistics. This adds a second structural view after Boolean mapping and allows ABC's reported logic depth/delay estimates to be inspected in the CI log.

**Interpretation limit:** ABC's built-in CMOS2 gate library is a generic technology model, not a characterized foundry library. These figures are not standard-cell area, picosecond timing, routed delay, power, or silicon measurements. The experiment is a repeatable topology screen only. A physical PPA comparison still requires a legally redistributable characterized library, explicit input/output timing constraints, and placement/routing on a defined process or FPGA target.


### First ABC mapping results

GitHub Actions run [#193](https://github.com/pirateal/MatrixFlow/actions/runs/51571372350) passed. The Yosys 0.52 log reports these final cell counts after the common `techmap; opt; abc -g cmos2; stat` flow:

| Layout | Topology | CMOS2 generic mapped cells |
|---|---|---:|
| 0 | Native arithmetic reference | 286 |
| 1 | 4×4 grouped carry lattice | 297 |
| 2 | Kogge–Stone-style prefix | 313 |
| 3 | Brent–Kung group-prefix | 322 |

In this run, native arithmetic remains the smallest mapped netlist. The grouped lattice is 11 cells (+3.8%) above native; Kogge–Stone is 27 (+9.4%); Brent–Kung is 36 (+12.6%). These are generic gate counts, not cell area or delay. ABC's `cmos2` mapping uses a simple generic gate set and does not provide characterized process timing. This experiment therefore gives a first Boolean-mapping comparison, not evidence that one design is faster.

The result is still useful: the explicit carry topologies have not yet demonstrated an area advantage at 16 bits. The next experiment should separate the adder datapath from the ALU opcode mux/logic and compare adder-only mapped networks under identical constraints; that will reveal whether the carry structure itself is being obscured by shared ALU logic.

## Integrated CPU coverage

The unified 16-bit CPU test now runs eight combinations: two register-file layouts crossed with four ALU layouts (native, 4×4 grouped lattice, Kogge–Stone-style, and Brent–Kung). It compares architectural state cycle by cycle while executing the same instruction/data-memory program.


## Standalone 16-bit adder comparison

To isolate the carry network from the ALU opcode decode and result-selection logic, the branch adds `matrixflow_adder16_compare.v` with four parameterized implementations and a shared equivalence testbench. All designs use the same 16-bit operands, carry-in and 17-bit result/carry interface. The testbench checks directed cases and 50,000 deterministic randomized vectors.

GitHub Actions run [#197](https://github.com/pirateal/MatrixFlow/actions/runs/51572118350) passed, including the standalone equivalence test and the common Yosys 0.52 `proc; flatten; opt; techmap; opt; abc -g cmos2; stat` mapping flow. The standalone adder mapped-cell results are:

| Layout | Standalone 16-bit adder | CMOS2 generic mapped cells |
|---|---|---:|
| 0 | Conventional arithmetic reference | 294 |
| 1 | 4×4 MatrixFlow grouped carry lattice | 222 |
| 2 | Kogge–Stone-style prefix | 241 |
| 3 | Brent–Kung group-prefix | 229 |

Unlike the earlier ALU-level comparison, the standalone comparison puts the carry datapath under test without the ALU's opcode-selection logic. In this run the grouped lattice maps to 72 fewer generic cells than native arithmetic (about 24.5% fewer), and is also smaller than the two explicit prefix alternatives. This is a meaningful positive result for the grouped carry topology in this particular synthesis flow.

It does **not** establish a 24.5% silicon-area reduction or a speed/power improvement. ABC `cmos2` counts are generic Boolean-network statistics; they are not characterized standard-cell area, routed wire cost, timing, or energy. The earlier ALU-level result remains valid and distinct: there, native arithmetic was smallest (286 cells) and the grouped implementation used 297. The difference demonstrates why datapath-only and whole-ALU measurements must be kept separate. The next step is to compare timing and wiring using a characterized target library or FPGA flow, while retaining the equivalence tests as the correctness gate.


## Nangate45 characterized-library mapping: standalone adders

GitHub Actions run [#200](https://github.com/pirateal/MatrixFlow/actions/runs/51575301973) passed on commit `f37048f029194e8598683ee924d98f8b69ca106f`. The workflow downloaded the Nangate45 typical-corner Liberty file and mapped each standalone adder with the same Yosys 0.52 / ABC flow and a common `-D 1000` delay target. Yosys imported 135 Liberty cell types; ABC used the combinational subset available to its mapper.

| Layout | Topology | Nangate45 mapped cell area (library units) |
|---|---|---:|
| 0 | Conventional arithmetic reference | 130.606 |
| 1 | 4×4 MatrixFlow grouped carry lattice | 98.952 |
| 2 | Kogge–Stone-style prefix | 119.168 |
| 3 | Brent–Kung group-prefix | 100.548 |

Within this mapping run, the grouped carry lattice has 24.2% less reported cell area than the conventional reference. Brent–Kung is 23.0% below the reference, and Kogge–Stone is 8.8% below. The grouped lattice is also 1.6% smaller than Brent–Kung in this particular mapped result. These figures are the sum of library cell-area attributes reported by Yosys, not physical die area.

This is a stronger comparison than the earlier CMOS2 generic gate count because the mapper is using a characterized standard-cell library. However, it remains a synthesis result, not a timing signoff or physical implementation. The `-D 1000` value is a common ABC mapping delay target; it is not a measured maximum frequency or proof that every candidate meets a 1 ns path. No input/output delays, clock constraints, wire parasitics, placement, routing, or power analysis are included. Nangate45 is a research/educational library and does not represent a manufacturable production process.

The standalone adder result is promising enough to justify a second stage: export mapped netlists and run a consistent static-timing/physical flow with explicit constraints. The earlier whole-ALU CMOS2 result remains separate and is not superseded by this adder-only table.


## Nangate45 mapping: complete 16-bit ALUs

GitHub Actions run [#203](https://github.com/pirateal/MatrixFlow/actions/runs/51576367333) passed, including the RTL simulation, CPU reference checks, and the new four-way complete-ALU mapping step. Each ALU was mapped with the same Nangate45 typical-corner Liberty file, Yosys/ABC passes, and ABC `-D 1000` target.

| Layout | Topology | Nangate45 mapped cell area (library units) |
|---|---|---:|
| 0 | Conventional arithmetic reference | 161.994 |
| 1 | 4×4 MatrixFlow grouped carry lattice | 177.156 |
| 2 | Kogge–Stone-style prefix | 178.220 |
| 3 | Brent–Kung group-prefix | 165.718 |

For the complete ALU, the MatrixFlow grouped-carry implementation is 9.4% larger than the conventional reference in this mapping run. Brent–Kung is 2.3% larger, while Kogge–Stone is 10.0% larger. The MatrixFlow grouped carry result is therefore **not** an area win at the complete-ALU level, despite its strong standalone-adder result (98.952 versus 130.606 library area units).

This is an important architectural distinction: isolating the carry network exposes a compact grouped-carry implementation, but the ALU's surrounding decode, Boolean operations, and result-selection logic change the total mapped result. The next optimization should target the integrated ALU structure—especially shared decode and result selection—rather than assuming the adder-only gain carries through unchanged.

As with the standalone mapping, these are Liberty cell-area sums after synthesis, not physical die area. ABC's `-D 1000` is a mapping target, not measured timing. There are no SDC constraints, parasitics, placement, routing, signoff timing, or power results in this experiment.


### Shared decode and masked-OR result-selection experiment

GitHub Actions run [#205](https://github.com/pirateal/MatrixFlow/actions/runs/51576816638) passed on commit `d2060fc144f3999db7ad277711cc1db3006e2b58`. Both the CPU reference and RTL simulation jobs completed successfully. The RTL job also completed the four-way standalone-adder and full-ALU Nangate45 mapping steps.

This revision shares one-hot opcode decode terms for ADD, XOR, AND and OR, then forms the ALU result with masked operation terms combined by OR. All four ALU layouts use the same selector structure, preserving an apples-to-apples topology comparison.

The complete-ALU Nangate45 area results are:

| Layout | Topology | Previous area (run #203) | Shared-decode area (run #205) | Change |
|---|---|---:|---:|---:|
| 0 | Conventional arithmetic reference | 161.994 | 169.176 | +4.4% |
| 1 | 4×4 MatrixFlow grouped carry lattice | 177.156 | 180.348 | +1.8% |
| 2 | Kogge–Stone-style prefix | 178.220 | 173.698 | −2.5% |
| 3 | Brent–Kung group-prefix | 165.718 | 168.378 | +1.6% |

The shared selector did not improve the conventional or MatrixFlow grouped-carry variants. It did reduce the Kogge–Stone ALU area by about 2.5%, but that candidate remains about 2.7% larger than the new conventional reference. Brent–Kung also remains slightly larger than conventional. Therefore, this experiment does not establish a whole-ALU area advantage for MatrixFlow.

The result narrows the next optimisation target: a common one-hot masked-OR selector is not universally beneficial under ABC mapping. The operation datapaths and selector should be co-designed and measured together; further work should examine Boolean factoring and per-opcode shared terms rather than assume a parallel OR structure is cheaper.

Run #205 uses the same Nangate45 typical-corner Liberty source and Yosys/ABC mapping recipe as run #203, including the common ABC `-D 1000` target. These are synthesis cell-area sums, not placed or routed area. The delay target is not a timing measurement; no SDC, parasitics, placement, routing, signoff timing, or power analysis is included.


## Independent selector and carry-network sweep

GitHub Actions run [#212](https://github.com/pirateal/MatrixFlow/actions/runs/51578012186) passed on commit `4319fb047f88ec40c068da0191a9007842391657`. The new testbench instantiated all eight combinations of four carry networks and two output selectors. Each was checked against the same independent expected-value model on directed carry cases, unsupported opcodes, every individual bit position, and 50,000 deterministic randomized operations. All eight matched.

The Nangate45 mapping results from that same run are:

| Carry network | Priority-mux selector area | Shared masked-OR selector area | Masked-OR change |
|---|---:|---:|---:|
| Native arithmetic | 160.930 | 139.650 | −13.22% |
| MatrixFlow 4×4 grouped carry | 169.442 | 144.172 | −14.91% |
| Kogge–Stone-style prefix | 167.314 | 150.024 | −10.33% |
| Brent–Kung group-prefix | 160.930 | 139.384 | −13.39% |

Within this controlled eight-way sweep, masked-OR maps smaller than the priority mux for every carry network. With masked-OR, the MatrixFlow grouped-carry ALU is 3.24% larger than native arithmetic; Kogge–Stone is 7.43% larger, while Brent–Kung is 0.19% smaller. This isolates the selector as a useful optimization, but it does not show that the MatrixFlow carry lattice reduces complete-ALU area.

The experiment is a separate parameterized comparison module, so the production CPU ALU and its default parameters were not changed. The mapped areas above are Yosys sums of Nangate45 Liberty cell-area attributes using the common ABC `-D 1000` target. They are not physical die area, measured delay, power, or routed results.

**Reproducibility correction:** the earlier workflow fetched the Nangate45 Liberty file from the repository's moving `master` branch. That means cross-run area figures could change if the upstream library file changes. The workflow now pins the Liberty source to OpenROAD-flow-scripts commit `6db8d4d4e61e09480e439870b1e083476d0304ad`. Future area comparisons should use this pinned source; historical run #203/#205 numbers should not be directly compared to run #212 until remapped with the pinned library.



## Fifth carry candidate: direct 4×4 local lookahead

GitHub Actions run [#219](https://github.com/pirateal/MatrixFlow/actions/runs/51580624465) passed on commit `e4ff2253ba0d6f028fdae8e5f414fa0080973af1`. The RTL job checked **ten combinations** (five carry networks × two selectors) against directed cases, unsupported opcodes, every individual bit position, and 50,000 deterministic randomized operations. All ten matched the independent reference. The CPU-reference job also passed.

The new **Layout 4 — direct 4×4 local lookahead** candidate uses closed-form four-bit group-generate equations and direct equations for the internal carries. Unlike Layout 1, it does not first build a local ripple chain to calculate group generate and then separately reconstruct local carries for the sum. It is isolated in the experimental comparison module; the production CPU ALU remains unchanged.

Run #219 maps all ten combinations against the pinned Nangate45 typical-corner Liberty file (OpenROAD-flow-scripts commit `6db8d4d4e61e09480e439870b1e083476d0304ad`) with the same Yosys/ABC recipe and `-D 1000` target:

| Carry network | Priority-mux area | Masked-OR area |
|---|---:|---:|
| Native arithmetic | 160.930 | 139.650 |
| MatrixFlow 4×4 grouped carry (Layout 1) | 169.442 | 144.172 |
| Kogge–Stone-style prefix | 167.314 | 150.024 |
| Brent–Kung group-prefix | 160.930 | 139.384 |
| Direct 4×4 local lookahead (Layout 4) | 163.058 | 140.714 |

For the masked-OR selector, direct local lookahead is **2.40% smaller** than the original MatrixFlow grouped-carry implementation (140.714 versus 144.172). It is much closer to the native reference: 0.76% larger than native arithmetic and 0.95% larger than Brent–Kung. The priority-mux result shows the same direction: Layout 4 is 3.77% smaller than Layout 1, but is not smaller than the native or Brent–Kung mapping.

This is a useful improvement within the MatrixFlow 4×4 family, not an overall ALU-area win. Brent–Kung and native arithmetic remain slightly smaller in the masked-OR comparison. The candidate is retained as an experiment rather than promoted to the production datapath.

All values are Yosys sums of Nangate45 Liberty cell-area attributes after synthesis. The common ABC `-D 1000` parameter is a mapping target, not a measured 1 ns path or maximum frequency. No SDC timing constraints, extracted parasitics, placement, routing, signoff STA, power, or silicon measurements are included. The comparison supports a mapped-area conclusion only.


## Seventh-network sweep: 2×8 and 8×2 carry partitions

The next experiment extends the isolated ALU comparison from five to seven carry networks. It adds two regular partition layouts while keeping the opcode logic and both result selectors unchanged:

- **Layout 5 — 8 groups × 2 bits (2-bit local lanes):** eight short local lanes, each exporting a group propagate/generate summary.
- **Layout 6 — 2 groups × 8 bits (8-bit local lanes):** two wider local lanes with the same summary interface.

Both candidates use the same parameterized partitioned-adder module. Within each lane, bit carries are formed locally; the lane exports its group generate and propagate values, and the group carry chain connects the lanes. This gives a controlled comparison of partition width and group count. It is a structural experiment, not a claim that either partition is inherently faster.

The expanded testbench instantiates seven carry networks crossed with both selectors (14 implementations total). It retains directed carry-boundary tests, unsupported opcodes, each individual bit position, and 50,000 deterministic randomized vectors per test run. The Nangate45 workflow maps all 14 combinations using the pinned Liberty file and identical Yosys/ABC settings. Results will be recorded only after the workflow completes successfully.

The production CPU ALU remains unchanged; these two candidates are isolated in the experimental comparison module. As with the earlier sweeps, Liberty area sums are synthesis mapping results, not routed area, timing signoff, power, or silicon measurements.


## Seven-network comparison: 2-bit and 8-bit partition lanes

GitHub Actions run [#226](https://github.com/pirateal/MatrixFlow/actions/runs/51585030107) passed on commit `08b6b9f8a67ff364cfc737e279f382c44d0c0b76`. Both the RTL simulation and CPU-reference jobs completed successfully. The RTL job passed the complete 14-instance comparison (seven carry networks × two selectors), including directed arithmetic and opcode cases, individual bit-position checks, and 50,000 deterministic randomized vectors. The full integration suite also passed: both register-file tests, four-bank memory, shared instruction/data bus, round-robin arbitration, fetch/execute sequencing, unified-memory CPU integration, and generic synthesis.

The two new topologies are:

- **Layout 5 — 8 groups × 2 bits:** eight short two-bit lanes, each exporting group propagate/generate. The present implementation uses a serial carry recurrence between the eight group summaries and a local recurrence inside each lane.
- **Layout 6 — 2 groups × 8 bits:** two wider eight-bit lanes using the same group-summary interface and serial group carry.

The measured Nangate45 cell-area sums from the same run are:

| Carry network | Priority-mux area | Masked-OR area | Masked-OR change vs priority |
|---|---:|---:|---:|
| Native arithmetic | 171.836 | 137.256 | −20.12% |
| MatrixFlow 4×4 grouped carry (Layout 1) | 169.442 | 144.172 | −14.91% |
| Kogge–Stone-style prefix (Layout 2) | 167.314 | 150.024 | −10.33% |
| Brent–Kung group-prefix (Layout 3) | 160.930 | 139.384 | −13.39% |
| Direct 4×4 local lookahead (Layout 4) | 163.058 | 140.714 | −13.70% |
| **8 groups × 2 bits (Layout 5)** | **156.940** | **134.596** | **−14.24%** |
| 2 groups × 8 bits (Layout 6) | 168.644 | 150.822 | −10.57% |

With the masked-OR selector, Layout 5 maps to **134.596 area units**, 1.94% below the native arithmetic reference in this run, 3.43% below the Brent–Kung option, and 6.64% below the original MatrixFlow 4×4 grouped-carry candidate. It is the smallest of the seven candidates in this sweep. The opposite 2×8 partition maps to 150.822, 9.88% above the native reference; partition width and group count clearly affect the mapped result.

The 8×2 candidate is an **area lead, not yet a speed lead**. Its group carry recurrence is serial across eight lanes, so a smaller cell-area sum may come with a longer carry dependency. The next architectural experiment should retain two-bit local lanes but compute group carries with a balanced prefix tree, then compare both area and a real timing estimate. The current Layout 5 should not be described as a parallel-prefix design.

**Cross-run reproducibility note:** the native arithmetic row differs from the earlier five-network run #219 (160.930/139.650 in #219 versus 171.836/137.256 in #226), while the other four shared topology rows repeat exactly. Both sweeps used the same pinned Nangate45 Liberty commit and mapping recipe, but the native baseline variation means the #226 same-run comparisons should be treated as authoritative for this table; historical native values must not be mixed across runs. A repeated-reference mapping check should be added before drawing cross-run conclusions about the native baseline.

The workflow uses the pinned Nangate45 typical-corner Liberty file from OpenROAD-flow-scripts commit `6db8d4d4e61e09480e439870b1e083476d0304ad`, Yosys 0.52 and the common ABC `-D 1000` mapping target. The reported values are sums of library cell-area attributes after synthesis. The ABC target is not a measured path delay or clock period. No SDC constraints, parasitic extraction, placement, routing, signoff STA, power analysis, or silicon measurements are included. Layouts 5 and 6 remain isolated in the experimental comparison module; the production CPU ALU was not changed.


## Eighth carry candidate: balanced prefix over eight 2-bit lanes

The next experiment retains the promising Layout 5 8×2 partition but replaces its serial group-carry chain with a balanced prefix network over the eight lane summaries. The new **Layout 7** computes two-bit lane propagate/generate pairs and combines them in three prefix stages spanning 1, 2 and 4 lanes. Each lane then uses its computed incoming carry for its two local sum bits.

This separates two questions that the seven-network sweep could not answer independently: whether two-bit local lanes are a useful area granularity, and whether a balanced inter-lane carry network can remove the serial dependency without erasing the area advantage. Layout 7 remains experimental and does not replace Layout 5 or the production CPU ALU.

The expanded testbench now compares eight carry networks crossed with both selectors (16 implementations). The workflow maps all 16 combinations with the same pinned Nangate45 library and Yosys/ABC settings. It also repeats both native-reference selector mappings twice in the same job and requires matching area outputs, to check within-run mapping repeatability after the native baseline changed between runs #219 and #226. Results will be added only after a workflow containing the updated eight-network test and repeatability step completes successfully.


### Balanced 8×2 prefix results — run #230

GitHub Actions run [#230](https://github.com/pirateal/MatrixFlow/actions/runs/51586178129) completed successfully on commit `b6cec0c8837b976ef3f8e0a73519d7165007f08b`. Both workflow jobs passed. The RTL testbench passed all 16 combinations (eight carry networks × two selectors), including directed/default-opcode checks and 50,000 deterministic randomized vectors. The 16 Nangate45 mappings completed, the repeatability step passed, and the remaining register-file, banked-memory, shared-bus, CPU-sequencing, unified-memory integration and generic-synthesis checks all passed.

The complete area sweep is:

| Carry network | Priority-mux area | Masked-OR area |
|---|---:|---:|
| Native arithmetic | 160.398 | 138.586 |
| MatrixFlow 4×4 grouped carry (Layout 1) | 169.442 | 144.172 |
| Kogge–Stone-style prefix (Layout 2) | 167.314 | 150.024 |
| Brent–Kung group-prefix (Layout 3) | 160.930 | 139.384 |
| Direct 4×4 local lookahead (Layout 4) | 163.058 | 140.714 |
| 8 groups × 2 bits, serial group carry (Layout 5) | 156.940 | **134.596** |
| 2 groups × 8 bits, serial group carry (Layout 6) | 168.644 | 150.822 |
| **8 groups × 2 bits, balanced prefix (Layout 7)** | **162.260** | **140.182** |

Layout 7's masked-OR area is 1.15% above the native reference and 0.57% above Brent–Kung. It is 2.52% smaller than the original MatrixFlow 4×4 grouped-carry implementation, but **4.15% larger** than Layout 5's serial 8×2 carry network. The simple serial 8×2 candidate therefore remains the area leader at 134.596.

The reason to keep Layout 7 is its carry topology, not its area result: eight lane summaries are combined in three prefix stages (distances 1, 2 and 4), instead of forwarding a carry serially through all eight lanes. This gives the group-level network a logarithmic prefix depth in the RTL structure, but no timing advantage has yet been measured. The balanced candidate remains experimental until a timing-constrained flow confirms whether the shorter logical dependency is useful after mapping and wiring.

**Native-reference repeatability:** the workflow repeated each native selector mapping twice in the same job. Priority-mux results were 160.398 and 160.398; masked-OR results were 138.586 and 138.586. The within-run repeatability check passed. The native values nevertheless differ from run #226 (171.836 and 137.256), while the six shared non-native topologies reproduce the same area values. The source of that cross-run native variation is not established; comparisons should use the native reference from the same run, not mix baseline values across different commits/runs.

The area values are sums of Nangate45 Liberty cell-area attributes produced by Yosys 0.52 / ABC using the pinned library and common `-D 1000` mapping target. This is not physical placement/routing, a clock-period measurement, signoff STA, power, or silicon evidence. The production CPU ALU remains unchanged.


## Constrained ABC timing-estimate pass

The workflow now adds a separate timing-oriented mapping pass for every carry-network/selector combination. The pass supplies the same two-line ABC constraint model to each candidate:

```text
set_driving_cell INV_X1
set_load 1.0
```

This models every primary input as driven by the Nangate45 `INV_X1` cell and applies a 1.0 fF load to each primary output. Yosys invokes ABC with the pinned Liberty file, this constraint file, and the common `-D 1000` ps mapping target. With `-constr`, the ABC flow performs timing-aware buffering/sizing and runs `stime -p`; the timing output is a Liberty-based estimate for the mapped logic under the declared IO model.

This pass is deliberately separate from the existing area-only sweep: its buffering and cell sizing can change mapped area. The reported delay must be labelled a **pre-layout ABC timing estimate**, not a measured clock period, routed path delay, or signoff timing result. No net parasitics, placement, routing, clock tree, setup/hold checks, or full SDC constraints are present. The driver/load assumptions are fixed benchmark inputs, not claims about a particular fabricated system.

Yosys command reference: [ABC technology mapping and timing constraints](https://yosyshq.readthedocs.io/projects/yosys/en/stable/cmd/index_passes_techmap.html).


## Constrained ABC timing estimates: run #234

GitHub Actions run [#234](https://github.com/pirateal/MatrixFlow/actions/runs/51586900159) completed successfully on commit `f8bfe131e51b1fd414737182f6239bba9f5cbcb2`. Both CPU-reference and RTL jobs passed. The 16-way equivalence test, all 16 area mappings, all 16 constrained timing mappings, the repeated native-reference measurements, and the complete CPU/register-file/memory integration checks passed.

The timing-oriented mapping pass used the same pinned Nangate45 Liberty file and common benchmark assumptions for every implementation: `INV_X1` as the primary-input driver, 1.0 fF on each primary output, no wire-load model, and ABC `-D 1000`. The following values are the delay estimates printed by ABC for each mapped candidate:

| Carry network | Priority-mux delay (ps) | Change vs native | Masked-OR delay (ps) | Change vs native |
|---|---:|---:|---:|---:|
| Native arithmetic | 636.12 | reference | 694.63 | reference |
| MatrixFlow 4×4 grouped carry (Layout 1) | **518.72** | **−18.46%** | **580.43** | **−16.44%** |
| Kogge–Stone-style prefix (Layout 2) | 685.53 | +7.77% | 616.05 | −11.31% |
| Brent–Kung group-prefix (Layout 3) | 643.07 | +1.09% | 655.31 | −5.66% |
| Direct 4×4 local lookahead (Layout 4) | 655.13 | +2.99% | 677.27 | −2.50% |
| 8 groups × 2 bits, serial group carry (Layout 5) | 635.10 | −0.16% | 652.20 | −6.11% |
| 2 groups × 8 bits, serial group carry (Layout 6) | 643.02 | +1.08% | 665.61 | −4.18% |
| 8 groups × 2 bits, balanced prefix (Layout 7) | 614.36 | −3.42% | 654.02 | −5.85% |

**The current timing leader is the original MatrixFlow 4×4 grouped-carry layout (Layout 1), with either selector.** Its estimated delay is 18.46% lower than native arithmetic with the priority mux and 16.44% lower with masked-OR. That comes with an area trade-off: in the same-run area sweep, Layout 1 is 5.64% larger than native arithmetic with the priority mux (169.442 versus 160.398) and 4.03% larger with masked-OR (144.172 versus 138.586). This is a mapped area/delay trade-off, not an unconditional win.

The 8×2 serial partition (Layout 5) remains the smallest masked-OR mapping (134.596 area units), but its priority-mux delay estimate (635.10 ps) is almost identical to native (636.12 ps). With masked-OR it is 6.11% below native. The balanced 8×2 prefix (Layout 7) gives a lower priority-mux delay estimate than the serial 8×2 candidate (614.36 versus 635.10 ps), but its masked-OR estimate is marginally higher (654.02 versus 652.20 ps) and its masked-OR area is 4.15% larger. Thus the balanced group-prefix topology does not dominate the serial partition across both selector choices.

**Interpretation limits:** these are ABC pre-layout delay estimates under one controlled input-driver/output-load model. The log reports `WireLoad = "none"`; interconnect parasitics are therefore not represented. These values do not include placement, routing, extracted RC, clock tree, setup/hold checks, a complete SDC, signoff STA, or power analysis. They are not measured CPU clock periods or guaranteed silicon delays. The 1000 ps ABC target is a mapping target; all reported ABC current delays were below it, so ABC reported that upsizing was not performed. Use the figures to rank candidates inside this synthesis experiment only; a physical timing flow is still required before making a hardware speed claim.

The two native mappings per selector were also repeated in the same run and matched exactly: priority mux 160.398 / 160.398 area units, masked-OR 138.586 / 138.586. This validates repeatability within that job; it does not yet explain the earlier between-run native-reference variation.


## Ninth carry candidate: sparse hierarchical prefix over 8×2 lanes

The next candidate retains eight two-bit lanes but changes the inter-lane network from the dense distance-1/2/4 prefix of Layout 7 to a sparse hierarchical tree. Four adjacent lane-pairs first form pair propagate/generate summaries, then two four-lane summaries are formed. A short downsweep computes the carry entering every lane. The intent is to reduce prefix-node count and wiring while avoiding the full serial carry chain of Layout 5.

This is a **sparse hierarchical group-prefix candidate**, not a new arithmetic function and not a claim of lower delay. It is added as Layout 8 in the isolated ALU comparison module. The production CPU ALU remains unchanged.

The verification matrix is expanded to nine carry networks × two selector implementations (18 instances), retaining directed cases, unsupported opcodes, per-bit tests, and 50,000 deterministic randomized vectors. The Nangate45 area and constrained ABC timing loops both include Layout 8 with the same library, driver, output load and mapping target. Results will be added only after all 18 equivalence checks, mappings, and the full CPU workflow pass.


## Nine-network ALU sweep including sparse 8×2 prefix — run #239

GitHub Actions run [#239](https://github.com/pirateal/MatrixFlow/actions/runs/51587651335) completed successfully on commit `5e26ebd7956ebd276f478cb1df08ea1848a24bfd`. Both CPU-reference and RTL jobs passed. The 18-way testbench reported:

```text
PASS: 18 combinations (9 carry networks x 2 selectors), directed/default-opcode and 50000 randomized vectors
```

All 18 Nangate45 area mappings, all 18 constrained ABC timing mappings, both repeated native-reference checks, the register-file tests, banked and shared-memory tests, arbitration, fetch/execute sequencing, unified-memory CPU integration, and generic synthesis completed successfully.

The full same-run results are:

| Carry network | Priority area | Masked-OR area | Priority delay (ps) | Masked-OR delay (ps) |
|---|---:|---:|---:|---:|
| Native arithmetic | 160.398 | 138.586 | 636.12 | 694.63 |
| MatrixFlow 4×4 grouped carry (Layout 1) | 169.442 | 144.172 | **518.72** | **580.43** |
| Kogge–Stone-style prefix (Layout 2) | 167.314 | 150.024 | 685.53 | 616.05 |
| Brent–Kung group-prefix (Layout 3) | 160.930 | 139.384 | 643.07 | 655.31 |
| Direct 4×4 local lookahead (Layout 4) | 163.058 | 140.714 | 655.13 | 677.27 |
| 8 groups × 2 bits, serial group carry (Layout 5) | **156.940** | **134.596** | 635.10 | 652.20 |
| 2 groups × 8 bits, serial group carry (Layout 6) | 168.644 | 150.822 | 643.02 | 665.61 |
| 8 groups × 2 bits, dense balanced prefix (Layout 7) | 162.260 | 140.182 | 614.36 | 654.02 |
| **8 groups × 2 bits, sparse hierarchical prefix (Layout 8)** | 164.122 | 139.650 | 593.19 | 673.60 |

Layout 8's priority-mux estimate is 6.75% below native arithmetic and 3.45% below the dense balanced 8×2 prefix. Its masked-OR estimate is 3.03% below native, but is slower than Layouts 5 and 7 and the Kogge–Stone candidate with that selector. In area, Layout 8 is 2.32% above native for the priority mux and 0.77% above native for masked-OR. It is close to, but does not beat, the native area reference or the serial 8×2 masked-OR area leader.

This is a useful middle point for the priority-mux design: the sparse hierarchy improves the estimated delay without the dense prefix area result, but it is not the best choice under masked-OR. Selector architecture is materially affecting the topology ranking; there is no single winning carry network independent of how results are selected.

The overall timing leader remains Layout 1 (MatrixFlow 4×4 grouped carry) under both selector models. The overall area leader remains Layout 5 (serial 8×2) under both selector models. Layout 8 remains an experiment; no production CPU ALU was changed.

The delay values use the same pre-layout ABC model documented above (`INV_X1` primary-input driver, 1.0 fF output load, `WireLoad = "none"`, pinned Nangate45 Liberty). They are not routed or extracted timing, not a clock-period measurement, and not silicon delay. Repeated native area mappings matched exactly within this run: 160.398 twice for priority mux and 138.586 twice for masked-OR.


## Tenth carry candidate: direct 4-bit lanes with parallel group prefix

Layout 9 combines two ideas that were previously tested separately:

- Each 4-bit lane computes group propagate/generate with closed-form Boolean equations and derives local sum carries directly from the lane's incoming carry.
- The four lane summaries are joined by explicit parallel group-carry equations, rather than a serial group-carry chain.

This is intended to test whether direct local equations can reduce the carry-generation duplication in Layout 1 while preserving its parallel inter-group carry structure. It is an isolated candidate in the comparison module only.

The testbench and both Nangate45 mapping sweeps are expanded to ten carry networks × two selector implementations (20 combinations). The same directed/default-opcode checks, per-bit tests, 50,000 deterministic randomized vectors, native mapping repeatability check, and full CPU integration suite remain enabled. Layout 9 has no measured result yet; no production CPU RTL is changed.


## Ten-network ALU sweep including hybrid 4×4 candidate — run #243

GitHub Actions run [#243](https://github.com/pirateal/MatrixFlow/actions/runs/51588237134) completed successfully. Both CPU-reference and RTL jobs passed. The RTL testbench reported:

```text
PASS: 20 combinations (10 carry networks x 2 selectors), directed/default-opcode and 50000 randomized vectors
```

All 20 Nangate45 area mappings and all 20 constrained ABC timing mappings completed. The native reference was repeated twice per selector and matched exactly. The full memory, register-file, bus, arbitration, fetch/execute, unified-memory CPU and generic-synthesis checks passed as well.

Layout 9 — **direct 4-bit local equations with parallel four-group lookahead** — produced:

| Candidate | Priority area | Masked-OR area | Priority delay (ps) | Masked-OR delay (ps) |
|---|---:|---:|---:|---:|
| Native arithmetic | 160.398 | 138.586 | 636.12 | 694.63 |
| MatrixFlow 4×4 grouped carry (Layout 1) | 169.442 | 144.172 | **518.72** | **580.43** |
| Kogge–Stone-style prefix (Layout 2) | 167.314 | 150.024 | 685.53 | 616.05 |
| Brent–Kung group-prefix (Layout 3) | 159.068 | 139.384 | 686.35 | 655.31 |
| Direct 4×4 local lookahead (Layout 4) | 163.058 | 140.714 | 655.13 | 677.27 |
| 8 groups × 2 bits, serial group carry (Layout 5) | 159.334 | **134.596** | 653.64 | 652.20 |
| 2 groups × 8 bits, serial group carry (Layout 6) | 168.644 | 150.822 | 643.02 | 665.61 |
| 8 groups × 2 bits, dense balanced prefix (Layout 7) | 162.260 | 140.182 | 614.36 | 654.02 |
| 8 groups × 2 bits, sparse hierarchical prefix (Layout 8) | 164.122 | 139.650 | 593.19 | 673.60 |
| **Hybrid direct 4×4 local + parallel group prefix (Layout 9)** | **165.186** | **141.512** | **555.27** | **684.87** |

For the priority-mux selector, Layout 9 is **12.71% faster by ABC's estimated delay** than native (555.27 versus 636.12 ps). It is also 2.51% smaller than Layout 1's area (165.186 versus 169.442), but it is 2.99% larger than the native area reference. In other words, Layout 9 gives up some of Layout 1's speed lead while reducing its mapped area.

With masked-OR, Layout 9 estimates 684.87 ps, only 1.40% below native (694.63 ps), and maps to 141.512 area units—2.11% above native. It does not approach the strongest masked-OR timing candidate, Layout 1 at 580.43 ps, or the area leader, Layout 5 at 134.596.

The hybrid therefore appears most interesting as a **priority-mux compromise**: it is not the fastest or smallest implementation, but it improves on the Layout 1 area while retaining a substantial estimated delay reduction relative to the native reference. The two selector modes should continue to be evaluated separately; the same carry network can rank quite differently depending on the selector.

**Cross-run caution:** in this run, the Brent–Kung priority area was 159.068 and the 8×2 serial priority area was 159.334. Those differ from the corresponding values in run #239 (160.930 and 156.940), even though those candidate RTL branches were not intentionally modified. The within-run native repeat check still matched exactly. The reason for these candidate-specific cross-run differences is not established, so use the run #243 table for within-run comparisons and avoid mixing area values from different runs without remapping a pinned source revision in one controlled job.

Timing assumptions and limitations are unchanged: Yosys 0.52 and ABC use the pinned Nangate45 typical Liberty file, `INV_X1` input drive, 1.0 fF primary-output load, no wire-load model, and the common 1000 ps mapping target. Delays are pre-layout ABC estimates, not routed timing, a clock-period measurement, signoff STA, power or silicon results. All candidates remain experimental; production CPU ALU RTL is unchanged.


## Full-candidate mapping repeatability — run #246

GitHub Actions run [#246](https://github.com/pirateal/MatrixFlow/actions/runs/51589204643) completed successfully. The workflow now repeats both the area-only and constrained-timing mapping for every candidate/selector pair: ten carry networks × two selectors × two repetitions for each mapping mode. All 40 repeated mappings matched their corresponding duplicate exactly.

The log confirms the final result:

```text
PASS: all 20 ALU combinations produced repeatable area and timing estimates
```

This strengthens the comparison method: each candidate's area and delay are reproducible within the same commit, tool version, pinned library, constraint model and runner invocation. It does not prove that every candidate's result is invariant across commits or tool/library revisions. The cross-run differences observed in runs #219/#226/#239/#243 remain recorded and should continue to be treated as non-comparable unless they are remapped together in one controlled run.

## Hybrid Layout 9 integrated as production ALU_LAYOUT=4 — run #250

Following the isolated run #243 results, the hybrid direct-local/parallel-group-prefix circuit was added to `von_neumann_cpu16_alu.v` as **ALU_LAYOUT=4**. It is now a selectable implementation of the real 16-bit CPU ALU rather than an isolated comparison-only module. The existing default (native) layout and prior layouts 1–3 remain available.

The production ALU equivalence test now instantiates five implementations: native, 4×4 grouped carry, Kogge–Stone, Brent–Kung, and the hybrid 4×4 prefix. GitHub Actions run [#250](https://github.com/pirateal/MatrixFlow/actions/runs/51589501244) reports:

```text
PASS: five production ALU layouts (native, 4x4 group-lattice, Kogge-Stone, Brent-Kung, hybrid 4x4 prefix) match on directed and 50000 deterministic randomized cases
```

The unified-memory CPU integration test was expanded from eight to **ten configurations**: two register-file architectures (conventional and MatrixFlow bit-plane) crossed with five ALU layouts (0–4). Each executes the same stored program containing immediate loads, addition, STORE, LOAD, XOR, zero-result branch and HALT. Architectural PC, halted state, all registers and zero flag are compared cycle-by-cycle; stored data is checked in each memory instance. The job log confirms:

```text
PASS: ten register-file/ALU layout combinations execute identical shared-memory program in 20 cycles
```

The workflow also runs generic synthesis on the full unified-memory CPU with ALU_LAYOUT=4 and both register-file layouts. Both mappings passed. The CPU-reference job, all earlier ALU/adder/memory tests, the ten-network area/timing sweep, all 40 repeatability mappings, CPU integration and generic synthesis all passed in run #250.

This closes a useful verification gap: Layout 9 is no longer only a mathematically equivalent combinational datapath; it has now executed as part of the complete instruction-fetch/execute/shared-memory CPU for both register-file implementations. It is still an experimental selectable layout. No claim of physical speedup or silicon area reduction is made from the pre-layout synthesis data.


## Eleven-network sweep: hierarchical 2×2 group prefix — run #256

GitHub Actions run [#256](https://github.com/pirateal/MatrixFlow/actions/runs/51590336615) completed successfully on commit `09320194a6ebb19ba23fd7aaf6d219fc7b511784`. The expanded RTL testbench covers eleven carry networks × two selectors (22 implementations), with directed/default-opcode checks, individual-bit cases and 50,000 deterministic randomized vectors. All 22 area mappings and all 22 constrained timing mappings passed. The workflow repeated each of those 22 area/timing pairs twice and required exact equality; all 44 repetitions matched. The full CPU/reference, register-file, memory-bus and unified-memory integration suite also passed.

Layout 10 — **direct local 4-bit carries with a two-level 2×2 hierarchy over the four group summaries** — produced these measurements in run #256:

| Carry network | Priority area | Masked-OR area | Priority delay (ps) | Masked-OR delay (ps) |
|---|---:|---:|---:|---:|
| Native arithmetic | 160.930 | 138.320 | 624.14 | 653.90 |
| MatrixFlow 4×4 grouped carry (Layout 1) | 169.442 | 144.172 | **518.72** | **580.43** |
| Kogge–Stone-style prefix (Layout 2) | 167.314 | 150.024 | 685.53 | 616.05 |
| Brent–Kung group-prefix (Layout 3) | 158.004 | 139.384 | 563.46 | 655.31 |
| Direct 4×4 local lookahead (Layout 4) | 162.792 | 136.192 | 632.17 | 744.95 |
| 8 groups × 2 bits, serial group carry (Layout 5) | 156.940 | **134.596** | 635.10 | 652.20 |
| 2 groups × 8 bits, serial group carry (Layout 6) | 168.644 | 150.822 | 643.02 | 665.61 |
| 8 groups × 2 bits, dense balanced prefix (Layout 7) | 162.260 | 140.182 | 614.36 | 654.02 |
| 8 groups × 2 bits, sparse hierarchical prefix (Layout 8) | 164.122 | 139.650 | 593.19 | 673.60 |
| Hybrid direct 4×4 local + parallel group prefix (Layout 9) | 165.186 | 141.512 | 555.27 | 684.87 |
| **Direct local 4×4 + hierarchical 2×2 group prefix (Layout 10)** | **160.398** | **141.512** | **616.21** | **684.87** |

For the priority-mux selector, Layout 10 is marginally below the native reference in both measured dimensions in this run: 160.398 versus 160.930 area units (−0.33%) and 616.21 versus 624.14 ps (−1.27%). It is 2.90% smaller than Layout 9 in area, but its delay estimate is 10.98% higher (slower). Compared with Layout 1, it is 5.34% smaller in area but 18.75% slower by the ABC estimate. Layout 1 remains the clear timing leader.

For masked-OR, Layout 10 maps to 141.512 area units and estimates 684.87 ps. Both are worse than the same-run native reference (138.320 and 653.90 ps). The masked-OR values for Layout 10 are identical to Layout 9 in this run; this is an observed mapping result, not proof that the RTL structures are identical.

Layout 10 is therefore a **small priority-mux compromise**, not a universal replacement. It does not beat the 8×2 serial Layout 5 area leader (134.596), and it is not close to the Layout 1 timing leader (518.72/580.43 ps). The new hierarchy is worth retaining for further work because it is slightly below native on priority-mux area and estimated delay in this run, but the margin is small and must be rechecked under a physical flow.

**Repeatability:** run #256 printed `PASS: all 22 ALU combinations produced repeatable area and timing estimates`. Each candidate/selector's area and timing was independently mapped twice in the same job with identical values. Cross-run differences between some unchanged candidates have still been observed in older runs; the within-run duplicate check makes this run's table reliable for same-run ranking but does not explain cross-run variation.

## Expanded complete-CPU operation coverage — run #256

The unified-memory CPU program has now been extended to exercise all four ALU functions at the instruction level, not just the combinational unit test. Across ten CPU configurations (two register-file layouts × five production ALU layouts), the program performs ADD, XOR, AND and OR; stores the ADD, AND and OR results to three data-memory addresses; reloads the ADD result; checks a taken zero-flag branch; skips a deliberately incorrect load-immediate; and halts.

The testbench compares PC, halted state, all registers and the zero flag cycle-by-cycle across every configuration. It also checks the stored values in shared memory. Run #256 reports:

```text
PASS: five production ALU layouts (native, 4x4 group-lattice, Kogge-Stone, Brent-Kung, hybrid 4x4 prefix) match on directed and 50000 deterministic randomized cases
PASS: 22 combinations (11 carry networks x 2 selectors), directed/default-opcode and 50000 randomized vectors
PASS: all 22 ALU combinations produced repeatable area and timing estimates
PASS: ten CPU configurations execute ADD/XOR/AND/OR, LOAD/STORE and branch program in 26 cycles
```

The production hybrid remains selectable as `ALU_LAYOUT=4`; it passed the five-way production ALU unit test and the full ten-configuration CPU integration test. The separate Layout 10 candidate remains comparison-only and has not been promoted into the production CPU. Run #256 also passed the production hybrid's generic synthesis and Nangate45 mappings, and the integrated CPU's generic synthesis with both register-file layouts.

All delay numbers above remain pre-layout ABC estimates under the fixed Nangate45 IO model. They are not routed path delays, clock-period guarantees, signoff STA, power or silicon measurements.
