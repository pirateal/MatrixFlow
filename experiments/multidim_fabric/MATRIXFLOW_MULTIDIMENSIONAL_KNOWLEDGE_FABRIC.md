# MatrixFlow Multidimensional Knowledge Fabric — CPU Prototype

**Status:** experimental six-axis sparse reference model; CPU correctness tests and descriptive benchmark, not a performance claim.

## Concept

A request enters at one address in a multidimensional structure. The structure can answer through several increasingly general mechanisms:

1. **Exact retrieval:** the exact coordinate and context already have a stored payload.
2. **Hierarchical retrieval:** a shared pattern covers several coordinates. More-specific patterns take precedence.
3. **Component reconstruction:** a recipe points to multiple precomputed component addresses. If every component is available, the engine assembles their payloads into an ordered tuple.
4. **Relationship routing:** on a miss, deterministic breadth-first traversal follows FP4-coded edges to an exact or hierarchical answer.
5. **Explicit miss / ambiguity:** missing components do not get invented; conflicting equally-specific hierarchy patterns return an ambiguous result rather than guessing.

The first implementation uses six logical coordinate axes. They are address/meaning axes, not six physical dimensions:

| Axis | Prototype role |
|---|---|
| X | primary subject / source |
| Y | relationship class |
| Z | transformation or result family |
| W | context / operating condition |
| V | route / destination selection |
| H | hierarchy level |

The reference model uses six-element integer coordinates. A later hardware mapping may assign axes to banks, planes, decoders, or address fields.

## Hierarchical matching

A hierarchy pattern uses an integer to constrain an axis and `None` as a wildcard. For example:

```python
(7, None, 2, None, 4, None)
```

matches coordinates whose X, Z, and V axes are 7, 2, and 4. Among matching patterns, the one with the most constrained axes wins. If two equally-specific matches disagree on payload, the lookup reports `ambiguous`; it does not choose arbitrarily.

This is a simple hierarchy rule for the CPU experiment. It is not yet a learned nonlinear transform or a tensor-network factorisation.

## Component reconstruction

A composition maps a target coordinate to an ordered list of component coordinates. In v1 each component is resolved by exact or hierarchical lookup. If all are available, the result payload is an ordered tuple of those stored payloads.

This demonstrates reuse across levels, but it is not free: the engine must read the recipe and resolve each component. The prototype deliberately does not silently run a missing component through a fallback computation. A missing component makes the composition unavailable, after which ordinary relationship routing may still find a complete answer.

## Relationship routing

On an exact/hierarchical/composition miss, breadth-first routing follows compatible edges. A destination can resolve to an exact answer, a hierarchical answer, or a composition whose components are all available. Each edge has an FP4-sized relation identifier (0–15), source, destination, and exact context. Search is deterministic, bounded by `max_hops`, and cycle-safe.

The lookup engine does not evaluate the underlying function for stored payloads. However, routing, wildcard comparisons, component assembly, and memory access are still operations with real time and energy cost. “No arithmetic for an exact stored answer” must not be confused with “no computation for every request.”

## Context safety

Every answer, pattern, composition, and edge is context-scoped. A result stored under one context cannot satisfy a request under another. This avoids treating a result for one operating condition as valid under a different condition.

## CPU tests and demonstration

The automated suite covers:
- six-axis coordinate and FP4 relation validation;
- exact direct lookup and one-/multi-hop routes;
- exact context isolation, cycle termination, and hop limits;
- hierarchy wildcard matching and specificity precedence;
- ambiguous equal-specificity patterns;
- composition from exact and hierarchical components;
- missing-component rejection and routed hierarchical destinations;
- metrics for requests, hit classes, records visited, and estimated storage.

Run from the repository root:

```bash
python -m unittest discover -s experiments/multidim_fabric -p "test_*.py" -v
python experiments/multidim_fabric/run_demo.py
python experiments/multidim_fabric/benchmark_multidim_fabric.py
```

GitHub Actions runs the suite and benchmark on an Ubuntu CPU runner, then uploads the JSON benchmark report as an artifact.

## Benchmark design

The deterministic benchmark uses a fixed seed and 64, 256, and 1,024 stored records, with 400 queries per size. It validates results before timing and compares:
- conventional evaluation of a small deterministic six-axis integer function;
- a flat Python exact dictionary;
- the fabric's exact lookup;
- wildcard hierarchy matching, both linear-scan and indexed;
- two-component reconstruction;
- one-hop relationship routing.

It reports median, p95, and mean nanoseconds per request, plus serialized-size estimates for each representation. The timing is measured one request at a time with `perf_counter_ns`; warm-up requests are excluded. All workloads have a 100% hit rate by construction, so this first benchmark isolates lookup-mode costs rather than measuring cache misses or realistic mixed traffic.

**Interpretation limits:** CPU runner timing is noisy and Python object overhead dominates this prototype. Pickle size is not Python heap usage, CPU cache occupancy, SRAM size, FPGA area, or ASIC area. The composition and route cases return tuples of precomputed components; they are not semantically identical to the scalar arithmetic baseline. Therefore, the results are descriptive costs for distinct mechanisms, not a direct speedup contest. No speedup, energy saving, or hardware density claim should be made from this benchmark.

The existing `estimated_payload_bytes` metric is also a rough model-level estimate, not a measured physical storage figure. The current hierarchy implementation scans a list of patterns, making its lookup cost depend on the number of stored patterns.

### First GitHub CPU result

The first run (Python 3.12.16, 400 requests per size, 100% hits) produced these median latencies:

| Stored records | Calculation | Flat dict | Fabric exact | Hierarchy scan | Composition | One-hop route |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 621 ns | 110 ns | 2,233 ns | 46,950 ns | 3,725 ns | 4,096 ns |
| 256 | 641 ns | 110 ns | 2,258 ns | 175,251 ns | 3,861 ns | 4,281 ns |
| 1,024 | 651 ns | 120 ns | 2,348 ns | 694,255 ns | 4,797 ns | 4,697 ns |

All benchmark correctness checks passed. In this deliberately small scalar calculation, the Python fabric exact path was slower than calculating the value directly, while a native Python dictionary lookup was much faster. The hierarchy scan grew from about 47 microseconds to about 694 microseconds as the pattern count increased sixteen-fold. Composition and route measurements include Python-level resolution and tuple assembly, so they are not a fair scalar arithmetic speedup comparison.

The first serialized-size estimates (64 / 256 / 1,024 records) were:
- flat exact table: 1,165 / 4,621 / 19,215 bytes;
- hierarchy patterns: 2,084 / 8,036 / 32,614 bytes;
- composition records: 4,726 / 18,934 / 78,081 bytes;
- routing edges plus answer records: 5,890 / 23,362 / 95,567 bytes.

### Indexed hierarchy follow-up

The next CPU experiment added a six-bucket candidate index. Each pattern is stored once under its first constrained axis and value. A query probes the six axis/value buckets for its coordinate; a matching pattern must appear in the bucket corresponding to its first constrained axis. The normal wildcard, specificity, context, and ambiguity checks are still applied to those candidates. A linear-scan mode remains available as a reference.

The follow-up run used the same 400 queries per size for both implementations:

| Stored records | Linear scan median | Indexed median | Observed reduction |
|---:|---:|---:|---:|
| 64 | 33,700 ns | 3,625 ns | 9.3× |
| 256 | 122,645 ns | 3,616 ns | 33.9× |
| 1,024 | 490,532 ns | 3,836 ns | 127.9× |

All correctness checks passed, including a new test comparing indexed and linear results across all six possible anchor axes, contexts, hits, and misses. In this synthetic workload the X-axis anchor values are unique, so the index produces very small candidate lists. The observed reduction is workload-specific; heavily overlapping patterns or poor anchor distributions can produce larger candidate buckets and worse results.

The serialized index estimates were 2,788 / 10,852 / 44,646 bytes for 64 / 256 / 1,024 patterns, compared with 2,084 / 8,036 / 32,614 bytes for the pattern records alone. This is an index-space trade-off, not a physical memory measurement. Even with indexing, the Python fabric's hierarchy path remains slower than a flat dictionary lookup in this benchmark.

The result supports a hardware direction worth testing: a banked anchor decoder feeding a smaller candidate-comparator set. The next benchmark should vary anchor-axis distribution and overlap deliberately, then include misses and mixed traffic before drawing broader conclusions.

### Mixed-traffic and anchor-distribution stress run

A further GitHub CPU run compared the indexed and linear implementations using identical 400-request streams, 256 / 1,024 / 4,096 patterns, two anchor distributions, overlapping two-axis patterns, and a mixture of known and absent contexts. The actual hit rate varied with pattern coverage (about 14–18%); the absent-context half of the stream always misses. Before timing, every indexed result was compared with the linear reference for hit status, result mode, and payload.

| Patterns | Anchor layout | Hit rate | Linear median | Indexed median | Reduction |
|---:|---|---:|---:|---:|---:|
| 256 | balanced | 14.25% | 65,850 ns | 4,818 ns | 13.67× |
| 256 | skewed | 15.00% | 67,702 ns | 5,608 ns | 12.07× |
| 1,024 | balanced | 14.00% | 262,542 ns | 11,226 ns | 23.39× |
| 1,024 | skewed | 18.00% | 244,650 ns | 17,937 ns | 13.64× |
| 4,096 | balanced | 17.25% | 1,064,515 ns | 37,386 ns | 28.47× |
| 4,096 | skewed | 15.25% | 1,008,416 ns | 69,846 ns | 14.44× |

All six stress cases passed the differential correctness gate, and the complete CPU suite passed 18 tests. The skewed layout costs more than the balanced layout at 4,096 patterns, consistent with larger candidate buckets. Even so, the index remained substantially faster than the linear scan in these tested cases. These are Python CPU-runner observations, not RTL throughput, latency, energy, or silicon results.

The mixed workload also makes an important distinction: a miss still performs address probes and, for known contexts, candidate checks. The absent-context misses are cheap because no context-specific buckets exist; a miss against a populated context with no matching wildcard pattern is more expensive. A future test should isolate those two miss classes and report candidate comparisons, not just elapsed time.

### Adaptive anchor selection and candidate-work accounting

The index now supports two insertion strategies:
- `first`: use the first constrained axis (the original index);
- `rarest`: among the pattern's constrained axes, choose the currently least-populated matching bucket.

The default is now `rarest`. A new randomized differential test checks the rarest strategy, first-anchor strategy, and linear reference over 300 overlapping patterns and 500 queries, including conflicting patterns and multiple contexts. The CPU workflow passed all 18 tests.

The latest 4,096-pattern stress results show why the choice should remain configurable:

| Layout | First-anchor median | Rarest-anchor median | Linear median |
|---|---:|---:|---:|
| Balanced | 74,940 ns | 130,453 ns | 1,974,804 ns |
| Skewed | 124,423 ns | 70,040 ns | 1,816,952 ns |

The rarest strategy helped in the skewed case but was slower in the balanced case. The selection heuristic is therefore not universally optimal; it is a workload-dependent placement policy, not a guaranteed speedup. The indexed path remained faster than the linear scan in both cases.

The lookup result's `records_visited` now counts candidate patterns examined, rather than only patterns that matched. For the adaptive index in the same run:
- balanced: median 126 candidates, p95 257, maximum 259;
- skewed: median 65 candidates, p95 373, maximum 589.

This is more useful for hardware estimation than elapsed Python time alone: it approximates the number of pattern comparators a serial implementation would need to evaluate. A parallel comparator bank could examine several candidates per cycle, but its area, fan-out, power, and arbitration costs still need RTL measurement.

The next improvement should test alternative placement policies against known query distributions, and compare serial candidate scanning with bounded parallel comparator groups. Do not assume the rarest policy is best for every matrix layout.

These results do **not** disprove the architectural idea. They show that the current Python implementation is not an accelerator and that a linear hierarchy scan is unsuitable as the lookup structure. The next experiment should index patterns by a constrained anchor axis (or a banked prefix) so a request examines a small candidate set rather than every stored pattern. The indexed implementation must preserve specificity, ambiguity, and context semantics, and be benchmarked against the scan implementation on the same query set.


## First RTL comparator-bank proof

The experiment now includes a parameterised six-axis wildcard comparator bank in:
- `experiments/multidim_fabric/rtl/matrixflow_hierarchy_comparator_bank.v`
- `experiments/multidim_fabric/rtl/tb_matrixflow_hierarchy_comparator_bank.v`

The module accepts a preselected candidate set from an upstream decoder. It evaluates all valid candidate patterns in parallel, counts constrained axes as specificity, selects the most-specific matching payload, and reports ambiguity if equally-specific matches disagree. It also reports the number of valid candidates compared and the number of matching patterns.

The Icarus testbench verifies:
1. A more-specific pattern overrides a general wildcard pattern.
2. Conflicting equal-specificity matches return `ambiguous` with no selected payload.
3. A query with no matching pattern returns an explicit miss.

GitHub CPU workflow run [#51780829059](https://github.com/pirateal/MatrixFlow/actions/runs/51780829059) passed the Icarus simulation, Yosys checks/synthesis, all 18 Python tests, the demo, and the benchmark. Yosys reported zero structural-check problems.

### Generic synthesis scaling

The workflow synthesised the same six-axis comparator bank with increasing candidate counts:

| Parallel candidates | Yosys generic cells |
|---:|---:|
| 4 | 977 |
| 8 | 2,094 |
| 16 | 4,441 |
| 32 | 9,211 |

This is close to linear growth for this implementation and synthesis flow. These are generic Yosys logic-cell counts, **not** FPGA LUTs, ASIC standard cells, area, timing, power, or a physical layout estimate. The module also assumes an upstream candidate-bank decoder has already selected the candidate set; that decoder and the memory/index structure are not included in these counts.

The RTL proof demonstrates the matching and priority semantics, not a complete memory fabric. The next hardware step is to implement the bank decoder and compare serial candidate evaluation against several bounded parallel comparator banks, including arbitration and request back-pressure.


### Request/response interface and back-pressure proof

The next RTL increment adds `matrixflow_hierarchy_lookup_port.v`, a registered ready/valid wrapper around the comparator bank. It atomically captures the six-axis query and candidate bundle, then holds the resulting hit/miss/ambiguity and payload stable until the consumer asserts `resp_ready`. While a response is stalled, `req_ready` is deasserted so a new request cannot overwrite the in-flight result. When a response is consumed, a replacement request may be accepted on the same clock edge.

The Icarus testbench checks a successful lookup, response stability across multiple stalled cycles, rejection of an overwrite while stalled, simultaneous consume/replace, and retirement of the final response.

**Scope boundary:** this is the protocol boundary and comparator integration, not yet the physical bank directory or candidate-list memory. Candidate bundles are still supplied by an upstream selector. The next hardware increment must implement lossless candidate gathering across the six anchor-axis buckets, with explicit overflow handling; silently truncating a bucket would risk false misses.

## Hardware implications and next experiments

A useful hardware path is to compare a banked prefix decoder, parallel pattern comparators, and a small composition directory. The benchmark now includes mixed hit/miss traffic, balanced/skewed anchor distributions, first/rarest placement policies, and candidate-comparison counts. Next isolate populated-context misses, then compare serial scanning with bounded parallel comparator groups before RTL. A nonlinear coordinate transform should be explored only with exact inverse and collision checks.

Only after CPU semantics and cost trade-offs are clear should we translate the protocol into RTL with request/ready/valid handshakes, arbitration, and back-pressure.


### Six-axis candidate gather proof

The next hardware block is `matrixflow_six_axis_candidate_gather.v`. It accepts the candidate-ID lists returned by six independently addressed anchor buckets, removes duplicate pattern IDs, and compacts the unique IDs into a bounded candidate vector. This matches the software index's key property: a query probes the coordinate's value in each of the six axis buckets, then evaluates the union of those candidates.

The block has an explicit overflow output. It asserts overflow if any bucket reports that its own list was truncated, or if the unique union exceeds `CANDIDATE_LIMIT`. A consumer must treat overflow as an incomplete lookup and must not accept a comparator hit/miss as authoritative. The module intentionally does not claim to implement SRAM/BRAM storage, bucket address decoding, or pattern-record fetch; those remain separate stages.

The Icarus test checks duplicate suppression across axes, compaction, unique-candidate capacity overflow, and propagation of upstream bucket overflow. The next integration step is to connect six bank-read interfaces to this gather stage, fetch the referenced pattern records, then feed the comparator and ready/valid response register. The complete request path must propagate overflow as an explicit retry/slow-path condition.


### Integrated six-axis lookup datapath

Added `matrixflow_six_axis_lookup_engine.v`, which composes three RTL stages: (1) gather and deduplicate IDs from six axis buckets, (2) fetch each referenced record from a flat pattern store, and (3) run the existing six-axis wildcard comparator bank. The bucket inputs represent the results of six independent address/decode reads; the physical SRAM/BRAM and address decoder are still outside this module.

A directory pointer to an invalid pattern-store entry is treated as corruption and raises overflow. Any upstream bucket overflow or candidate-union overflow also suppresses the hit and payload. Therefore a partial candidate set cannot produce an authoritative answer. The testbench checks a real lookup with duplicate IDs across buckets, two matching candidates with specificity selection, a nonmatching candidate, invalid record-pointer handling, and upstream overflow propagation.

This is now an integrated combinational lookup datapath, not yet a complete clocked memory subsystem. The next stage is to register the six bucket read results and pattern-store response, add explicit latency/ready-valid handling across the full pipeline, and test throughput and back-pressure end-to-end.


### Registered two-stage lookup pipeline

Added `matrixflow_six_axis_lookup_pipeline.v` as a first clocked integration step. Stage 1 atomically captures the six bucket-result lists, flat pattern-store image, and query coordinate. Stage 2 evaluates the captured bundle through the integrated gather/fetch/compare engine and registers the response. The ready/valid protocol permits a new request to enter the input stage while an older response is stalled, then blocks further requests when both stages are occupied. A consumed response can be replaced by the next completed response on the same edge.

The new Icarus testbench checks:
- the registered request-to-response latency;
- the correct most-specific lookup result and counters;
- acceptance of one buffered request while the output is stalled;
- stable response data during multiple back-pressure cycles;
- no over-acceptance while both stages are occupied;
- same-edge retirement and replacement with an ambiguous response;
- final response retirement.

**Important physical boundary:** this is a two-stage protocol and register proof, not yet a realistic synchronous SRAM/BRAM implementation. To keep this first test self-contained, it captures the pattern-store image as part of the request bundle. That is intentionally a large register model and must be replaced by banked synchronous memories, address generation, read latency, and memory-response alignment before area or timing claims are meaningful. The bucket lists are still supplied as already-read inputs; the bucket directory and physical memory remain future work.

GitHub CPU workflow now runs this pipeline test after the combinational integrated-engine test. The next hardware increment should replace the captured flat store with a banked synchronous record memory and explicitly pipeline the six bucket reads, candidate union, record fetch, compare, and response stages.


### Six-bank synchronous anchor memory prototype

Added `matrixflow_six_axis_bucket_memory.v` as the first physical-memory-oriented directory block. It contains six independent anchor-axis banks. A lookup supplies the six coordinate values and reads one bucket from every bank in parallel, with registered outputs one clock later. Each bank has an independent write/clear port, so six axis buckets can be updated concurrently. Per-bucket overflow metadata travels with the read result.

The module defines read-first behaviour for a same-cycle read and write: the lookup sees the pre-edge bucket contents. Clearing a bucket invalidates all of its slots and clears its overflow flag. A write updates one slot and the bucket's overflow status. Bucket capacity management and setting overflow when an insertion cannot fit remain responsibilities of the directory builder; the memory block preserves and reports that status.

The CPU testbench checks independent axis addressing, multiple entries in one bucket, parallel reads across different axes, registered read-valid timing, and overflow metadata. GitHub Actions now runs this test alongside the existing lookup tests.

**Physical implementation boundary:** this is a synthesizable RTL memory model with six logical read/write banks, not yet a placed FPGA/ASIC memory implementation. Actual BRAM/SRAM inference, port mapping, memory initialization/loading, clock constraints, and timing/area must be checked against a target device. It is only the bucket directory: candidate record fetch is still a separate multi-read problem. The next integration step is to align these synchronous bucket outputs with candidate gathering and then implement a bounded, banked pattern-record fetch stage without reverting to a full-store register snapshot.


### Bank-local memory organization and synchronous gather frontend

The bucket directory was refactored from one flat array with six logical read addresses into six generated, independent packed-word memories. Each axis bank stores a complete bucket as one word: candidate IDs, a valid-slot bitmap, and overflow metadata. This is a better inference target than a single flat memory with six unrelated read ports: each generated bank has one synchronous read and one write/clear port. A lookup reads one bucket from each bank in parallel.

The RAM arrays are deliberately not reset. Resetting every memory location would make block-memory inference harder and needlessly turn a memory initialization problem into a large reset network. The directory builder or initialization sweep must clear every bucket that may be queried before use. The testbench was corrected to initialize all six addressed buckets; reading untouched memory is undefined and must not be used to infer an empty bucket.

Added `matrixflow_six_axis_bucket_lookup_frontend.v`, which directly connects the registered six-bank read outputs to the bounded candidate gather. Its `response_valid` marks the cycle in which the gathered candidates and overflow metadata belong to the request. The test exercises duplicate candidate suppression across axes, a two-entry unique union, and propagation of a bucket's incomplete-list flag.

This frontend has no response back-pressure yet; it is a one-cycle read interface with a combinational gather result. A production path still needs an elastic response register, pattern-record memory with bounded multi-read strategy, and end-to-end latency/throughput tests. The packed-word memory shape is a synthesis-friendly RTL intent, not proof that a particular FPGA/ASIC tool maps it to BRAM/SRAM. Target-specific synthesis and timing remain required.


#### Directory bit budget and timing contract

For axis width (A), bucket depth (D), and candidate-ID width (I), the six-bank directory's logical storage is:

[
B = 6 \cdot 2^A \cdot (D I + D + 1) \text{ bits}
]

The terms are candidate IDs, one valid bit per slot, and one overflow bit per bucket. With the default (A=8, D=4, I=8), this is 56,832 bits (7,104 bytes) before implementation overhead. This is only the anchor directory; pattern records and their storage are separate. It is a logical capacity estimate, not a measured BRAM/ASIC area.

The bucket-memory read latency is one rising edge. The frontend exposes `response_valid` alongside the gathered candidate vector after that edge. The current frontend can accept a lookup every cycle and therefore has a nominal one-request-per-cycle initiation interval when the consumer samples every valid response. It has no output-ready input: a stalled consumer will lose later responses. Add an elastic response stage before treating it as a general streaming interface.
