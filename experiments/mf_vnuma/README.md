# MatrixFlow MF-vNUMA v0.1

**Status:** executable CPU reference model.

This prototype creates one global byte-address space divided into 4 KiB pages. Eight logical nodes can read and write any allocated address. Pages have an initial owner and node-local read caches. Coherence uses **single-writer / multiple-reader**: before a write, cached copies on other nodes are invalidated and ownership moves to the writer.

The runtime reports local/remote reads, bytes transferred, ownership changes, invalidations and per-node activity. A node-aware executor dispatches independent tasks to per-node thread pools.

Run:

~~~bash
cd experiments/mf_vnuma
python3 -m unittest -v
python3 -c "import json; from runtime import benchmark; print(json.dumps(benchmark(), indent=2))"
~~~

## Important boundary

v0.1 is an **in-process reference model**. Its eight page stores and executor pools run inside one Python process on one runner. It does not combine the actual RAM of eight GitHub VMs, expose Linux NUMA nodes, provide hardware cache coherence, or execute arbitrary unmodified x86 binaries across the network.

Next we replace page-owner calls with authenticated MFC1 messages to the real eight workers. Transfers will be page-sized or larger: network round trips cannot serve as individual CPU loads/stores.

## Roadmap

1. v0.1: global addresses, page ownership, invalidation, scheduling and correctness tests.
2. v0.2: live eight-runner page transport over MFC1.
3. v0.3: remote native x86-64 workload execution.
4. v0.4: QEMU/userfaultfd guest-memory integration research.

CI timings are diagnostic; compare equivalent runner classes and repeated runs before performance claims.
