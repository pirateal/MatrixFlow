# MatrixFlow ALU experiment: byte arithmetic from FP4 and bit planes

## Objective

The first reusable hardware block is an 8-bit ALU. This experiment compares three representations of the same architectural operation:

1. **Scalar golden model** — ordinary integer arithmetic.
2. **Bit-plane model** — Boolean propagate/generate and explicit carry transfer across eight bit positions.
3. **FP4/nibble model** — two base-16 digits, with a carry from the low nibble into the high nibble. Subtraction similarly propagates borrow.

The point is not to assume that FP4 automatically makes an 8-bit ALU smaller. The point is to identify whether the MatrixFlow representation exposes useful regularity, parallelism, reuse, or a different physical implementation.

## Exact equations

For bit position i, let Aᵢ and Bᵢ be input bits, Cᵢ the carry-in, Pᵢ = Aᵢ XOR Bᵢ and Gᵢ = Aᵢ AND Bᵢ. Then:

- Sᵢ = Pᵢ XOR Cᵢ
- Cᵢ₊₁ = Gᵢ OR (Pᵢ AND Cᵢ)

For nibble addition:

- L = Aₗ + Bₗ + C₀
- Sₗ = L mod 16; C₄ = floor(L / 16)
- H = Aₕ + Bₕ + C₄
- Sₕ = H mod 16; C₈ = floor(H / 16)

The two nibbles are not independent. The inter-nibble carry is essential. For subtraction, the low-nibble borrow feeds the high nibble.

## Exhaustive correctness plan

- Addition: every pair A,B in [0,255], with carry-in 0 and 1.
- Bit-plane result must equal scalar result including carry, zero, negative and signed overflow.
- FP4/nibble result must equal scalar result including all flags.
- Subtraction: every pair A,B in [0,255], with borrow-in 0 and 1; compare nibble result with scalar result.
- Boundary vectors include 0x0F + 1, 0xFF + 1, 0x10 - 1 and 0 - 1.

This is 131,072 addition vectors and 131,072 subtraction vectors. These checks establish functional equivalence for the modeled operations, not speed or physical efficiency.

## Next hardware-oriented experiments

1. Generate truth tables for half-adder, full-adder, and 4-bit carry groups.
2. Compare ripple carry with carry-lookahead and prefix forms.
3. Explore a 4D tensor with axes `(lane, bit_or_nibble, signal, local_state)`; test whether grouping several full-adder stages changes data movement or reuse.
4. Emit synthesizable Verilog for each candidate and compare synthesis area, critical path, fanout and switching activity on the same target library/FPGA.
5. Only then test event-driven/handshake control. An event simulation is not evidence of a zero-delay or zero-energy circuit.

## Measurement discipline

Record source commit, Python/tool versions, CPU model, warm-up policy, repetitions, input vectors, elapsed time, peak memory, and exact correctness checks. Compare implementations on identical inputs. Report both software runtime and hardware synthesis results separately. Do not convert an operation-count reduction into a power claim without physical measurements.
