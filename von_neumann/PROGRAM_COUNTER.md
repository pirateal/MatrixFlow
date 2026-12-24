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
