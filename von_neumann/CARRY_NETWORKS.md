# Carry networks and MatrixFlow cell composition

The next structural question after an 8-bit arithmetic proof is whether local arithmetic cells can be composed into larger blocks without losing exact carry semantics.

## 4-bit carry group

For each bit i:

- `pᵢ = aᵢ XOR bᵢ` (propagate)
- `gᵢ = aᵢ AND bᵢ` (generate)
- `cᵢ₊₁ = gᵢ OR (pᵢ AND cᵢ)`
- `sᵢ = pᵢ XOR cᵢ`

A four-bit group has:

- group propagate `P = p₃ p₂ p₁ p₀`
- group generate `G = g₃ OR p₃g₂ OR p₃p₂g₁ OR p₃p₂p₁g₀`
- outgoing carry `Cout = G OR (P AND Cin)`

The reference code includes both a ripple model and expanded lookahead equations. The exhaustive tests compare all 16 × 16 × 2 input combinations and compose two groups across every 8-bit input pair and carry-in.

## MatrixFlow mapping hypothesis

Treat one full-adder cell as a local transition object with input axes `(A, B, Cin)` and output axes `(Sum, Cout)`. A 4-bit group composes four such objects along a carry-dependency axis. A 2×4-bit byte ALU composes two groups, while the low-to-high carry is an explicit inter-cell connection.

This is intentionally not restricted to a symmetric matrix. Candidate representations include:

- a 2×2×2 input truth lattice for each full-adder cell;
- a 4-position carry chain with local state and output planes;
- a group-level `(lane, bit-position, signal, control)` tensor;
- separate generate/propagate planes plus a carry-resolution network.

The next experiment is to synthesize ripple and lookahead RTL using the same target and compare cell area, logic depth, routing/fanout and switching. In software, an expanded equation can still run slower than a loop; the intended comparison is structural and ultimately physical.
