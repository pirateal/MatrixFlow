# MatrixFlow Research Guide

This guide accompanies the Swarm Deck V3 Research Centre. It describes the project's concepts and the distinctions that should be preserved when explaining or measuring them.

## 1. Scope and terminology

MatrixFlow explores programmable logical structures represented with compact values and arranged in matrix and multidimensional layouts. The practical execution target is conventional CPU hardware with ordinary memory and cache hierarchies. It is not a claim that CPU clocks are removed, nor that current software executes on a physical FPGA.

Use the phrase **programmable circuit model with cache-local execution** when describing the intended model. It captures the architectural direction without suggesting a change to the physical CPU.

In this project context, **FP4** refers to four-bit values and logical descriptors used by the experiments. It should not be conflated automatically with every floating-point FP4 format used in machine-learning quantization. A four-bit value can encode a value, truth-table descriptor, compact state or another project-defined symbol depending on the operator.

## 2. The four-bit domain

A four-bit cell has 16 possible bit patterns: unsigned values 0 through 15, or hexadecimal values 0x0 through 0xF.

For a cell addition operation that wraps to four bits:

- Output value = (a + b) modulo 16.
- Carry = 1 when a + b is at least 16, otherwise 0.

Keeping the carry separate is important. A modulo-16 cell operation and a multi-cell integer addition are related, but not identical. Multi-cell arithmetic must define how carries propagate between positions.

## 3. Two-input Boolean descriptors

A Boolean function with two inputs has four input combinations. This guide uses the order 00, 01, 10 and 11. The output for each combination can be stored in a four-bit descriptor.

For descriptor d and inputs a, b:

- index = 2a + b
- output = (d shifted right by index) AND 1

This convention means descriptor bit 0 corresponds to input 00, bit 1 to 01, bit 2 to 10, and bit 3 to 11. Stating bit order is essential because other conventions reverse or permute descriptor bits.

There are exactly 16 possible two-input Boolean functions. They include constants, identity functions, negations, AND, OR, XOR, XNOR, NAND, NOR, implication and other elementary combinations. The Circuit Lab exposes the descriptor and the input/output table.

The descriptor is a compact representation of a truth table. It does not by itself specify physical circuit layout, how multiple descriptors are connected, or how much execution time a composition requires. Those questions belong to the circuit-composition and runtime layers.

## 4. Boolean algebra, GF(2) and Z16

These mathematical systems should be kept distinct.

### Boolean algebra
Boolean values are 0 and 1. Operators such as AND, OR and NOT act on those values. XOR is addition modulo two for individual bits.

### GF(2)
GF(2) is the finite field with two elements. Addition and multiplication are performed modulo two. In particular, addition in GF(2) is XOR.

### Z16
Z16 denotes integers modulo sixteen. A four-bit wrapping sum is naturally represented in this ring. For example, 14 + 5 = 19, and 19 modulo 16 is 3. Overflow information can be preserved separately as a carry.

It is possible to use four-bit cells to store Boolean descriptors and also to represent elements of Z16, but the interpretation changes with the operation. Avoid describing every four-bit operation as GF(2) arithmetic.

## 5. Matrix and multidimensional structures

A matrix is an arrangement of values with explicit dimensions and an index convention. A 4×4 matrix contains 16 values. A 4×4×4 cube contains 64 values. Higher-dimensional tensors generalise this representation.

For every structure, document:
1. Dimensions and axis order.
2. Element encoding and valid range.
3. Indexing and traversal order.
4. The operation being applied.
5. Whether the transformation is lossless.
6. The expected output and correctness test.

Different layouts can represent the same logical data. Changing physical order may change locality and access patterns even when the abstract computation is unchanged.

A multidimensional lattice is a structured arrangement of cells and relationships. A visual cube in a browser is an explanatory view; it does not prove that the same physical memory layout is used by a native runtime.

## 6. Circuit fabric and composition

The circuit-fabric direction treats small functions as reusable components. A two-input Boolean descriptor is one possible primitive. Larger functions can be assembled from smaller functions, for example:
- Half adders and full adders.
- Multi-bit adders.
- Comparators.
- Multiplexers and selectors.
- Small ALU fragments.
- Control and routing functions.

For each component, the library should specify input pins, output pins, truth function, encoding, composition rules, reference implementation and exhaustive or property-based tests.

For a small finite input space, exhaustive verification is often practical. A four-bit input has only 16 values; two four-bit inputs have 256 combinations. Exhaustive tests can validate a primitive or small composition against a trusted reference implementation.

A compiled lookup table or descriptor is a representation choice, not by itself evidence of speed. A performance claim requires measurements against an appropriate baseline on named hardware.

## 7. CPU execution and cache locality

The CPU remains the physical execution engine. MatrixFlow's cache-compute research studies how a programmable logical structure can be arranged and evaluated so data is reused close to the processor.

A simplified memory hierarchy includes registers, L1 cache, L2 cache, last-level cache (often L3), and main memory. Exact topology and sizes depend on the processor. Cache capacity is only one aspect; associativity, line size, core sharing, prefetching, memory bandwidth and access pattern also matter.

### Blocking and tiling
Blocking divides a large operation into smaller regions. If the active tile fits in a useful part of the cache hierarchy, repeated accesses can reuse data before it is evicted.

### Fused pipeline
A fused pipeline attempts to reuse intermediate values or tiles across adjacent stages rather than repeatedly materialising and re-reading full intermediate arrays. The implementation must preserve the original computation's exact semantics.

### Layout comparison
A fair layout comparison keeps the logical operation, input data, data type, output and correctness checks constant. It changes the layout or traversal policy being studied.

### Benchmark discipline
Record CPU model, architecture, cache details, OS, compiler and flags, workload shape, data type, warm-up policy, repetitions, timing source, checksum and baseline. A browser benchmark is useful for education but is not a substitute for native measurements or hardware performance counters.

Avoid claims that a larger reported cache automatically makes a workload faster. Cache topology and working set must be measured together.

## 8. Crystalline Computation Architecture (CCA)

CCA is a MatrixFlow research framing for structured computation across connected logical elements. When presenting CCA, distinguish the architectural hypothesis from a particular validated implementation.

An experiment report should say what structure was built, what operation it performs, what the baseline was, how correctness was established, and which hardware was used. A result from one workload should not be generalised to all computations.

The Swarm Deck overview intentionally describes CCA as a research theme. Detailed experimental claims should link to the exact paper, report, commit or workflow artifact that supports them.

## 9. Distributed worker fabric

The distributed runtime has several independent responsibilities:

- **Controller:** maintains worker registry, pool state, leases, task records and health events.
- **Worker:** authenticates, advertises inventory and capabilities, claims tasks and returns results.
- **Task lease:** gives a worker bounded ownership of a task.
- **Retry:** makes work eligible for another attempt after failure or lease expiration.
- **Standby capacity:** reserves eligible worker capacity that can be promoted when an active slot is lost.
- **Transport:** carries authenticated multiplexed communication between controller and workers.

A task being queued, leased or acknowledged is not the same as a task being successfully completed. Completion should be based on a worker result plus validation. For deterministic tasks, compare output to an expected value or checksum.

A failover demonstration is only complete when a real failure is injected, the controller records the role transition, affected work is safely released or re-leased, and the system proves that the work completes or remains in a known recoverable state.

## 10. Security and observability

The public dashboard should remain a read-only presentation layer. It may expose deliberately selected information such as worker identifiers, coarse status, role, CPU model, logical CPU count, cache inventory, memory totals, storage totals, task counts and recent events.

It should not expose:
- SSH or remote shell access.
- Worker RPC or private control methods.
- Raw Ollama, llama.cpp or other model server ports.
- API keys, passwords, private TLS material or tunnel tokens.
- Private filesystem paths, environment variables or unfiltered process data.
- Unredacted network interface and address information.

Worker admission and stream encryption belong to the authenticated transport. Public ingress must not become a shortcut around these boundaries.

## 11. AI and tool-using agents

Language models can assist with planning, explaining, generating candidate code and classifying work. They do not replace deterministic validation.

A useful multi-agent workflow can separate:
1. Planner: turns a request into a bounded task plan.
2. Engineer: produces an implementation or task payload.
3. Verifier: checks expected outputs, logs and evidence.

For infrastructure tasks, agent access should be permission-scoped. Public demonstrations should use sandboxed or bounded endpoints. Model-generated output is untrusted input until validated.

## 12. Experiment provenance template

Every important MatrixFlow experiment should publish:

| Field | Required information |
|---|---|
| Goal | Exact question being tested |
| Implementation | Source paths and commit SHA |
| Input | Shape, size, encoding and generation method |
| Baseline | Reference implementation and compiler/runtime |
| Hardware | CPU, architecture, cache and memory |
| Environment | OS, kernel, compiler, flags and runtime settings |
| Correctness | Exhaustive tests, checksums, invariants or reference comparison |
| Measurement | Timing method, warm-up, repetitions and aggregation |
| Results | Raw values, units and any omitted outliers |
| Limitations | Unverified assumptions and known bottlenecks |
| Reproduction | Exact command or workflow link |

The V3 Experiment Catalogue lists browser-side demonstrations and the corresponding native experiments required to make engineering claims.
