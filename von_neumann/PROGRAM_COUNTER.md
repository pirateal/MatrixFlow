# 8-bit Program Counter

## Contract

The PC is an 8-bit state register with modulo-256 increment. On each rising edge, priority is synchronous reset, then load, then increment enable, then hold. Load and enable may be asserted together; load wins. Reset wins over all controls.

## Representations

- Conventional: one 8-bit word register.
- MatrixFlow: eight 1-bit state planes, reconstructed as the 8-bit PC value.

Both have exactly eight state bits. This is a layout experiment, not a storage reduction claim. Both RTL versions currently use a conventional binary increment expression; the MatrixFlow representation is not yet a new adder topology. A later experiment can replace the increment path with the validated multidimensional prefix network and measure it.

## Verification

Python golden-model tests compare word and plane state over 50,000 deterministic cycles, including wraparound and priority conflicts. RTL testbench compares both implementations over directed cases and 10,000 deterministic pseudo-random cycles. The GitHub Actions workflow compiles and runs the RTL testbench.


CI note: the first RTL job correctly caught a workflow shell-continuation typo (two trailing backslashes were emitted). The workflow command has been corrected to use single shell continuations; the next push-triggered run will validate the corrected command.

The next CI attempt found one remaining doubled shell continuation on the second RTL source line. All three source-line continuations have now been normalized to one backslash; awaiting the subsequent workflow result.


## First generic synthesis result (Yosys 0.52)

Both RTL variants passed the same directed and 10,000-cycle deterministic randomized simulation in GitHub Actions run 51553228977. The full workflow also passed the ALU, 8-bit adder topologies, 16-bit group-prefix adder, 32/64-bit prefix adders, and register-file equivalence tests.

After generic Yosys processing (proc, flatten, opt, stat), both PC variants produced the same five generic cells:

| Metric | Conventional | MatrixFlow bit-plane |
|---|---:|---:|
| Generic cells | 5 | 5 |
| $add | 1 | 1 |
| $mux | 2 | 2 |
| $reduce_bool | 1 | 1 |
| $sdffe | 1 | 1 |
| Wire bits | 45 | 61 |

This initial synthesis does **not** show a logic-cell reduction for the transposed state representation; it shows 16 more intermediate wire bits in the MatrixFlow version. These are generic synthesis statistics, not mapped area, timing, routing, or power. The next meaningful test is to use a distinct MatrixFlow increment network and compare mapped implementations under the same FPGA/ASIC cell library and constraints.
