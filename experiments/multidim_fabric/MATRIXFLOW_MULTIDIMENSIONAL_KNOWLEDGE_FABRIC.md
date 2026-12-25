# MatrixFlow Multidimensional Knowledge Fabric — CPU Prototype

**Status:** experimental reference model; CPU correctness prototype, not a performance claim.

## Purpose

Test the idea that a request entering one logical dimension can be routed to another dimension that already stores the required answer or a reusable relationship. An exact hit should retrieve a stored payload without evaluating the underlying function. A relationship hit follows stored edges until it reaches a node with a context-compatible answer.

The first implementation uses six logical coordinate axes. These are address/meaning axes, not six physical dimensions:

| Axis | Prototype role |
|---|---|
| X | primary subject / source |
| Y | relationship class |
| Z | transformation or result family |
| W | context / operating condition |
| V | route / destination selection |
| H | hierarchy level |

The reference model stores coordinates as six-element integer tuples. A later hardware mapping may assign axes to banks, planes, decoders, or address fields.

## Request path

1. Validate the six-coordinate request and context.
2. Check the exact-answer index.
3. On a miss, traverse compatible stored relationships in deterministic breadth-first order.
4. Stop at the first node with an answer for the same context.
5. Return the stored payload and route; otherwise report a miss.

No arithmetic is performed by the lookup engine in this prototype. The BFS routing itself is still work: it reads records, compares coordinates and context, and maintains a visited set. It is therefore incorrect to describe every request as computation-free.

## Data model

- **Answer record:** coordinate + context + opaque payload.
- **Relationship record:** source coordinate + relation code + destination coordinate + context.
- **Request result:** hit/miss, exact/direct or routed mode, payload, path, hop count, records visited.

Context is exact-match in v1. This prevents a result stored for one condition from silently satisfying a request under another condition. There is no fuzzy matching or invented fallback.

## What is being tested

- Six-axis coordinate validation.
- Direct exact retrieval.
- One-hop and multi-hop relationship routing.
- Context isolation.
- Cycle termination and deterministic path selection.
- Explicit misses for unreachable requests.
- Counters for requests, direct hits, routed hits, misses, hops, and records visited.

## Important limits

This is a sparse graph/index reference model, not yet a dense six-dimensional tensor, FPGA implementation, associative-memory circuit, or NPU. A stored answer is only reusable when its key and context match. A missing answer cannot be conjured from the lattice. More precomputed answers consume storage; relationship traversal consumes latency and energy. The experiment must compare both against a conventional calculation baseline before claiming an advantage.

## Run on CPU

From the repository root:

```bash
python -m unittest discover -s experiments/multidim_fabric -p "test_*.py" -v
python experiments/multidim_fabric/run_demo.py
```

The GitHub Actions workflow runs these same tests on an Ubuntu CPU runner.

## Next engineering steps

1. Add packed fixed-width coordinates and FP4 relation identifiers.
2. Compare dictionary indexing, sorted sparse arrays, and banked lookup layouts.
3. Measure memory bytes, lookup latency, visited records, and baseline arithmetic cost on identical workloads.
4. Add multi-path arbitration and compositional reconstruction only after single-path correctness is established.
5. Map the validated protocol to RTL with request/ready/valid handshakes and back-pressure tests.
