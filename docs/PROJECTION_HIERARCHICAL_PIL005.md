# PIL-005 — Hierarchical Projection Memory Method

## Question

Can a coarse source-cluster router plus local projection fields reduce candidate scanning while retaining retrieval and multi-hop accuracy, without giving the hierarchy a larger architecture-specific memory budget than a flat projection field?

## Synthetic graph

- 512 and 2,048 entities.
- Four relation types, each a bijective source-to-target map.
- 8, 16, 32 and 64 balanced source clusters.
- Each relation begins as a within-cluster permutation. Controlled swaps between different clusters introduce approximately 10% cross-cluster edges while preserving a bijection.
- Entity codes are deterministic complex64 phase vectors. The flat field uses 3,072 dimensions at 512 entities and 6,144 dimensions at 2,048 entities.

The same generated relation map and entity codebook are used for the flat and hierarchical methods in each paired configuration.

## Flat projection baseline

For relation r, the flat field is the sum over every edge of element-wise complex phase binding between the source key and the target code. A query unbinds the source key from the field and scores the result against all entity codes. The candidate scan therefore visits all N entities.

## Hierarchical projection method

1. Each entity query carries a 16-coordinate complex router prefix. The router compares that prefix with stored cluster prototypes; it does not use the source ID as a hidden routing shortcut.
2. Each relation/cluster pair has a local field containing only edges whose source and target both belong to that cluster.
3. The local field is built from that cluster's coordinate slice of the shared entity codebook. Its decoded value is scored only against candidate entities in the selected cluster.
4. Cross-cluster edges are stored in a sorted escape index keyed by source and relation. An escape entry returns the exact target ID and occupies 12 bytes (64-bit key plus 32-bit target).

This is deliberately a hybrid architecture: local projection memory handles intra-cluster edges, while an explicit compact index handles cross-cluster edges. The escape index is not free and is included in the budget.

## Equal-memory rule

The flat architecture-specific budget is

B = relation_count × code_dimensions × sizeof(complex64).

The hierarchical allocation charges:
- local fields: relation_count × cluster_count × local_dimensions × 8 bytes;
- router: cluster_count × 16 × 8 bytes;
- cluster directory: one byte per entity;
- escape index: 12 bytes per cross-cluster edge.

local_dimensions is the largest integer value for which the sum does not exceed B. Any remaining bytes are reported as budget slack. The common entity codebook, including per-entity router prefixes, is shared by both methods and reported separately, not assigned selectively to either architecture.

A conventional exact sparse-adjacency array is also measured as a separate representation baseline. It is not forced into the projection-field budget because its storage semantics are different.

## Measurements

- Known-edge top-1 retrieval over 8 sampled source queries per relation (32 sampled queries per configuration).
- Noisy router top-1 accuracy (complex Gaussian noise, sigma 0.10).
- Mean candidate entities scanned per query.
- Estimated bytes accessed per query from explicit field, router, candidate and escape-index dimensions. These are analytical estimates, not hardware cache-counter readings.
- Median end-to-end batch time over two repeats on x86-64 and ARM64.
- Exact 1-, 2-, 3- and 4-hop path composition over 8 sampled start entities per seed (16 independent starts across the two seeds).
- Persistent local-field, router, cluster-directory and escape-index byte accounting.

Two independent deterministic seeds run on each architecture. The aggregator requires x86-64 and ARM64 discrete outcomes to match for each paired seed before writing the summary.

## Limits

The experiment uses synthetic, balanced, clustered permutation graphs and supplied entity codes. Cross-cluster retrieval is exact because it uses the explicit escape index; this must not be described as projection-only retrieval. Runtime and estimated-byte figures are software-level measurements, not cache-counter evidence. The sparse exact baseline is expected to be very compact and fast, but represents a different exact data structure. No GPU, CUDA, physical optical hardware, open-vocabulary inference, or general-intelligence task is involved.


## Important router qualification

In the implemented pilot, every entity is given the explicit complex cluster-prototype signature for its assigned cluster in a 16-coordinate query prefix. Routing therefore tests whether the supplied cluster signature selects its corresponding local tile under modest input noise. It does not learn clusters from raw entity semantics or infer a partition from an unlabelled graph. The signature and router prototype storage are both accounted for: prototypes in the field budget, per-entity router prefixes in the common entity-codebook accounting.
