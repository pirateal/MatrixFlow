# MatrixFlow Kernel Contract and Adapter Interface

**Status:** interface proposal for the multi-architecture kernel programme.  
**Scope:** semantic and buffer contract; transport is deliberately out of scope.

## 1. Design rule

A common interface must make kernels composable without pretending they share one algebra. The common layer describes identity, state ownership, invocation, validation, results and adapter declarations. Each kernel retains its own state domain, algebra, topology, operators and update semantics.

The interface is not a universal instruction set and does not require converting every kernel into FP4, bytes, GF(16), Z16 or floating point.

## 2. Required kernel descriptor

Every executable kernel publishes a versioned descriptor with these fields:

| Field | Meaning |
|---|---|
| `kernel_id` | Stable, globally unique MatrixFlow identifier. |
| `contract_version` | Version of the descriptor/invocation contract. |
| `kernel_version` | Version of the kernel's mathematical semantics. |
| `state_domain` | Native symbol/value domain and validity constraints. |
| `algebra` | Exact operations and constants used by the kernel. |
| `topology` | Coordinate system, shape, adjacency and boundary rules. |
| `operator` | Exact transformation/update equation and ordering. |
| `execution_model` | Synchronous/asynchronous semantics, buffer ownership and barriers. |
| `serialization` | Canonical state encoding, byte order and versioning. |
| `fixtures` | Deterministic inputs, expected outputs/digests and fixture version. |
| `implementations` | Available implementations, language, ISA constraints and supported platforms. |

Unknown or inapplicable fields must be explicitly marked; adapters may not infer missing semantics from a kernel name.

## 3. Invocation lifecycle

A kernel invocation has five stages:

1. **Describe:** resolve `kernel_id`, contract version and kernel semantic version.
2. **Validate:** check input domain, shape, topology parameters, fixture/schema version and implementation compatibility.
3. **Execute:** run the kernel's native operation without hidden conversion or mutation of caller-owned input.
4. **Verify:** validate output shape/domain and any requested exact reference/digest checks.
5. **Return:** provide output state plus the exact implementation/version and execution metadata.

The generic invocation envelope carries identity and opaque typed payloads; it does not prescribe the internal arithmetic:

- `invocation_id`
- `kernel_id`
- `contract_version`
- `kernel_version`
- `implementation_id` (optional selector; otherwise deterministic dispatch policy)
- `parameters` (kernel-defined, schema-validated)
- `input_payload` (kernel-native serialized state)
- `verification_profile` (optional exactness/test request)

The result carries the matching invocation and kernel versions, native output payload, status, validation evidence and execution metadata. A kernel must reject unsupported contract or semantic versions rather than silently reinterpret them.

## 4. Adapter contract

An adapter is a separately versioned mapping between two declared kernel domains. It must declare:

- source and destination `kernel_id` / semantic versions;
- input and output state schemas;
- mapping algorithm and parameters;
- whether the mapping is bijective, injective, surjective or lossy;
- exactness guarantee and any error/rounding bounds;
- information discarded or auxiliary state required for reconstruction;
- deterministic fixtures and a reverse/inverse test when an inverse is claimed.

A conversion is never considered lossless merely because it returns the same number of bytes or symbols. If a mapping cannot preserve the source semantics, it must be labelled as an approximation or lossy projection.

## 5. Execution and concurrency invariants

- Input buffers are immutable for the duration of an invocation unless the descriptor explicitly specifies in-place semantics.
- Parallel implementations must define ownership of output regions and synchronization points.
- A synchronous iterative kernel reads one complete current-state generation and writes a disjoint next-state generation; the generation barrier occurs before the next iteration.
- Output must be independent of worker scheduling unless nondeterminism is explicitly part of the kernel semantics.
- Serial/reference implementations remain available as semantic oracles where practical.
- Performance and hardware metadata are descriptive evidence, not correctness criteria.

## 6. Weighted 4D lattice example

The weighted 4D lattice descriptor must preserve its own semantics:

- state domain: GF(16), polynomial basis modulo `x^4+x+1` (0x13);
- tile shape: `2×2×4×4`, with four-dimensional periodic global coordinates;
- topology: eight orthogonal neighbours;
- coefficients: `1 + ((3a + 5b + 7c + 11d + 2r) mod 15)`;
- operator: field-XOR weighted neighbour aggregation, followed by the specified inverse-affine S-box;
- execution: synchronous ping-pong state; all outputs for one iteration read the same immutable generation.

This descriptor must not relabel the field as Z16 or IEEE FP4. A different architecture supplies its own algebra and topology under the same outer invocation lifecycle.

## 7. Transport boundary

The contract is transport-agnostic. When kernels become distributed, the adapter should bind this invocation/result envelope to the existing MatrixFlow authenticated bidirectional networking and routing fabric. This document does not introduce a second network, authentication scheme, relay, or transport protocol.

## 8. Promotion gates

Before the interface is treated as stable:

1. implement descriptor validation and version rejection;
2. implement one native invocation adapter for the weighted 4D kernel;
3. verify canonical serialization round trips and deterministic fixtures;
4. add a second, mathematically distinct kernel without changing the generic envelope;
5. test adapter exactness/loss declarations;
6. only then bind invocations to the existing MatrixFlow network.


## 9. First executable contract implementation

The proposed outer contract now has a small Python implementation:

- `experiments/computational_architecture/kernel_contract.py` defines the
  versioned invocation/result records and descriptor/invocation validation.
- `experiments/computational_architecture/weighted_4d_adapter.py` is the
  first native adapter. It accepts canonical one-byte-per-GF(16)-symbol
  buffers, validates kernel and contract versions, invokes the independent
  weighted 4D reference, and returns a typed result envelope.
- `experiments/computational_architecture/weighted_4d_kernel_descriptor.json`
  is the machine-readable descriptor for this kernel.

The adapter is deliberately local and transport-neutral. It does not yet
connect to a remote worker or network stream. Its x86-64 and ARM64 CI tests
passed in
[run 52933487089](https://github.com/pirateal/MatrixFlow/actions/runs/52933487089),
including descriptor validation, a complete side-2 invocation whose output
matches the golden SHA-256 fixture, and rejection of unsupported contract and
kernel semantic versions.

This is the first implementation slice, not yet a stable public ABI. The next
steps are to add a canonical wire encoding for invocation/result envelopes,
a second mathematically distinct kernel adapter, and cross-adapter tests before
binding it to the existing MatrixFlow networking fabric.


## 10. Canonical wire encoding implementation

The first wire representation is implemented in
`experiments/computational_architecture/kernel_wire.py`:

- UTF-8 JSON envelope with a versioned schema identifier;
- sorted object keys and compact separators for deterministic encoding;
- binary input/output payloads encoded as strict standard Base64;
- exact field-set validation and rejection of unknown wire schema versions;
- invocation and result round-trip support.

The wire tests verify byte-for-byte deterministic re-encoding, invocation
round-trip, result round-trip, invalid Base64 rejection and unknown-schema
rejection. Both x86-64 and ARM64 passed the full invocation, wire, reference,
portable C++ and historical differential workflow in
[run 52933649462](https://github.com/pirateal/MatrixFlow/actions/runs/52933649462).

This JSON/Base64 format is an initial canonical application envelope, not a
claim of bandwidth efficiency. A compact binary encoding can be evaluated
later while preserving the same semantic contract and fixture behaviour.


## 11. Second, mathematically distinct kernel adapter

A second adapter now uses the same outer invocation and wire contract for a
narrow Babylonian S60 operation: exact unsigned base-60 positional addition.

Its semantics are recovered from the existing S60 implementation at pinned
commit `743f3a806893bbf94048dd425f17ffd2d0b7c6ce`, specifically
`experiments/babylonian_s60/s60.py:add_digits`. The programme branch contains
an independently executable reference, descriptor and adapter:

- `s60_unsigned_add.py`
- `s60_unsigned_add_descriptor.json`
- `s60_unsigned_add_adapter.py`

The scope is intentionally narrow: unsigned integers represented by
most-significant-first digits in 0..59. It does not claim to implement signed
S60 numbers, fixed-point scale alignment, division, or the full S60 C engine.
Reserved digit values 60..255 are rejected. A carry fixture verifies
`[59,59] + [1] = [1,0,0]`.

The S60 adapter uses the same canonical invocation/result JSON/Base64 encoding
as the weighted 4D GF(16) adapter. Its exact carry fixture, reserved-value
rejection and wire round trip passed on x86-64 and ARM64 in
[run 52933974365](https://github.com/pirateal/MatrixFlow/actions/runs/52933974365).

This demonstrates that the common envelope can carry two different native
domains without translating one into the other's algebra. It is not yet a
cross-kernel computation: no adapter between GF(16) and S60 has been declared,
and no lossy or lossless conversion is implied.


## 12. Local registry and two-kernel dispatch

`experiments/computational_architecture/kernel_registry.py` now provides an
explicit local registry. It accepts only registered descriptors and executor
functions, rejects duplicate or unknown kernel IDs, validates invocation
versions, and checks that result identity/version fields match the request.
It does not dynamically load arbitrary plugins.

The registry test registers both the GF(16) weighted 4D kernel and the
unsigned S60 addition kernel, dispatches a decoded wire invocation to the
weighted 4D adapter, dispatches an S60 carry workload without changing its
digit domain, and checks duplicate/unknown-kernel rejection. Both x86-64 and
ARM64 passed in
[run 52934154679](https://github.com/pirateal/MatrixFlow/actions/runs/52934154679).

The current architecture-neutral path is therefore:

`descriptor → invocation → canonical wire envelope → local registry → native adapter → result → canonical wire envelope`.

It remains a local execution path. Authentication, remote scheduling, routing,
reconnect/failover and durable task delivery are not implemented here; those
must reuse the established MatrixFlow networking and worker infrastructure.


## 13. Explicit mapping contract and executable property checks

A separate mapping registry now provides an explicit place to declare conversions
between native domains without adding implicit conversion to kernel dispatch:

- `mapping_contract.py` defines versioned mapping descriptors, source and
  destination domain identifiers, and the declared mathematical properties:
  bijective, injective, surjective, lossy, and inverse availability.
- The registry rejects contradictory property declarations, duplicate or
  unknown mapping IDs, inverse claims without an executable inverse, and
  functions that violate the byte-buffer boundary.
- Mapping is opt-in by mapping ID. Kernel registration and dispatch never
  select or apply a mapping automatically.

The test suite exhaustively round-trips all 256 one-byte values through an
identity bijection and round-trips empty, textual, full-byte-range and larger
buffers. A deliberately lossy first-byte projection demonstrates a declared
non-injective, surjective mapping and rejects inverse use. Contradictory
property combinations and missing inverse implementations are rejected.

This is a property-declaration and execution framework, not a mathematical
proof engine: callers remain responsible for establishing that a mapping's
declared properties hold over its stated source and destination domains.
No GF(16)-to-S60 conversion is introduced or implied. The new tests are part
of the x86-64 and ARM64 semantic qualification workflow.


## 14. Canonical unsigned integer ↔ Babylonian S60 mapping

The first non-identity cross-representation mapping is now implemented in
`experiments/computational_architecture/s60_integer_mapping.py`.

It maps between two explicitly canonical encodings of the same mathematical
set, the non-negative integers:

- Source: minimal unsigned big-endian bytes. Zero is exactly one zero byte;
  positive values may not have a leading zero byte.
- Destination: most-significant-first base-60 digits, one digit per byte,
  with every digit in 0..59. Zero is exactly one zero digit.
- Forward and inverse operations use arbitrary-precision integer arithmetic.
  Neither side has a fixed-width overflow or signed/fixed-point interpretation.

The descriptor declares a bijection, injective and surjective, non-lossy,
with an executable inverse. The mapping is registered explicitly and is not
inserted into kernel dispatch as an implicit conversion.

The test suite checks known radix boundaries (including 59/60, 3599/3600),
exhaustively round-trips the first 100,000 non-negative integers, and checks
deterministic large values up to 4096 bits. It rejects empty and leading-zero
integer encodings, empty/noncanonical S60 digit sequences, and reserved digit
values above 59.

This establishes an exact representation mapping for unsigned integer
values. It does not map GF(16) field elements or weighted 4D lattice states
to S60 arithmetic, and it does not imply that the two kernels share an
algebra. The test is included in the x86-64 and ARM64 qualification workflow.


## 15. Typed kernel graph and explicit mapping composition

A small DAG executor is now implemented in
`experiments/computational_architecture/typed_kernel_graph.py`. Its graph
nodes declare their input and output domains, and its edges connect named
ports. Graph validation rejects mismatched domains, unknown nodes or ports,
duplicate incoming connections, unconnected required inputs, invalid mapping
directions and cycles. Kernel nodes resolve only through the explicit local
kernel registry; mapping nodes resolve only through the explicit mapping
registry.

The end-to-end fixture composes the existing unsigned S60 addition kernel
with the canonical integer/S60 mapping:

1. Two externally supplied S60 digit buffers enter typed source nodes.
2. The S60 kernel adds them in its native base-60 domain.
3. An explicit inverse mapping converts the result to canonical unsigned
   big-endian integer bytes.
4. An explicit forward mapping reconstructs canonical S60 digits.
5. A typed output node returns the reconstructed result.

The graph test checks the carry fixture `[59,59] + [0,1] = [1,0,0]`,
zero operands, larger multi-digit operands, exact result reconstruction,
domain mismatch rejection, mapping direction validation, missing external
inputs and invalid byte-buffer inputs. The graph is a local composition
prototype; it does not yet schedule distributed nodes, stream intermediate
buffers, or add network transport. The qualification workflow runs this test
on both x86-64 and ARM64.


## 16. Bounded graph wire format and authenticated Mux exchange

The typed graph now has a canonical UTF-8 JSON wire representation with a
fixed schema ID, sorted keys and compact separators. It serializes graph
metadata only—node kinds, named ports, domain IDs, kernel/mapping IDs and
edges. It never serializes Python code, callbacks or executable plugins.
Deserialization rejects unknown fields, unsupported schema versions,
noncanonical encodings, oversized graphs and oversized wire documents.
The executor also captures named intermediate byte buffers when a trace is
requested, enforces exact external input sets and checks declared kernel output
ports.

A two-worker integration harness,
`experiments/computational_architecture/remote_s60_graph.py`, reuses the
existing MatrixFlow reverse-link stack:
- `BridgeController` worker authentication and run-bound HMAC proof;
- pinned inner TLS via `TLSByteStream`;
- `MuxTunnel` bidirectional multiplexed streams;
- `VirtualPortRegistry` worker/service allowlisting;
- loopback-only typed-graph service on each worker.

Each worker sends its serialized graph plus two S60 operands to the other
worker. The receiving worker deserializes the graph, resolves only its
pre-registered S60 kernel and integer/S60 mapping, executes it, and returns
the final result plus named intermediate buffers. The sending worker verifies
the independent arbitrary-precision integer sum, each intermediate stage and
the trace digest. Both workers also send a digest report to the controller.

The x86-64/ARM64 semantic workflow runs this full TLS/Mux two-process exchange
on each architecture. This proves the existing authenticated transport can
carry a serialized typed graph and its intermediate results between separate
worker processes on each runner. It is a local-process transport integration
test, not yet a cross-runner WAN execution qualification. No networking
implementation or authentication policy was replaced.


Hosted cross-architecture evidence: [semantic and authenticated graph exchange
run 52937138965](https://github.com/pirateal/MatrixFlow/actions/runs/52937138965)
passed on both Ubuntu 24.04 x86-64 and ARM64. Both worker processes authenticated,
exchanged graph tasks in both directions, returned five intermediate buffers,
and passed the integer oracle and trace-digest checks. The controller received
two independent worker reports per architecture. The run is a local-process
transport qualification, not a cross-runner WAN claim.
