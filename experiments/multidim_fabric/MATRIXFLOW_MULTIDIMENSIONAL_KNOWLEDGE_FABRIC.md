# MatrixFlow Multidimensional Knowledge Fabric — CPU Prototype

**Status:** experimental six-axis sparse reference model; CPU correctness tests, not a performance claim.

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

## CPU tests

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
```

GitHub Actions runs the same suite on an Ubuntu CPU runner.

## Measurements and limitations

The current `estimated_payload_bytes` is a rough model-level estimate, not measured Python heap usage, SRAM bytes, or hardware area. The current data structure is a sparse dictionary/list graph with linear scans over hierarchy patterns. No speedup or energy reduction is claimed.

The next comparison should use identical query sets and report:
- exact/hierarchical/composed/routed hit rates;
- lookup latency distribution and CPU instructions or operation counts;
- number of patterns, edges, components and records visited;
- actual serialized bytes and Python memory separately;
- baseline arithmetic time and memory for the same answers;
- scaling with hierarchy depth, branching factor, and query locality.

A useful hardware path is to compare a banked prefix decoder, parallel pattern comparators, and a small composition directory. Only after CPU semantics and cost trade-offs are clear should we translate the protocol into RTL with request/ready/valid handshakes, arbitration, and back-pressure.

## Next engineering steps

1. Add reproducible synthetic workloads with controlled overlap and hit rates.
2. Compare a conventional calculation baseline, flat exact table, hierarchical patterns, and composed lookup.
3. Measure memory and latency across increasing lattice sizes.
4. Explore nonlinear coordinate transforms as an optional indexed layer, with exact inverse/collision checks.
5. Map the best measured design to RTL and verify it with Icarus/Yosys.
