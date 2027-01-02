# PIL-004 — Conflict-Aware Projection Graphs

PIL-004 tests a separate conflict-marker channel and longer compositional paths in local-butterfly projection memory.

## Graph model

- 128, 512 and 2,048 synthetic entities.
- Four relation types, each represented by a separate projection field.
- One permutation edge per entity and relation.
- Each relation memory is built by binding source/relation keys to transformed target codes and superimposing the records.
- A subset of source/relation keys receives a second, conflicting target value.

No 2-, 3- or 4-hop composite relation is stored. Path queries retrieve an edge, use the decoded entity as the next source, and continue until the final target.

## Conflict-aware channel

A second projection field stores a special conflict marker for each key with two competing values. The readout correlates a query against the marker and uses a threshold calibrated on separate conflicted and clean keys.

This is intentionally a small explicit status channel: it tells the system that a fact is ambiguous, rather than trying to decide which of the two alternatives is true. It is measured for conflict recall and false alarms. The normal relation memory still contains both values.

## Unknown and incomplete inputs

The open-set readout calibrates top-score and top-two-margin thresholds on known and independently generated unknown subjects. Unknowns are rejected against the supplied graph vocabulary; this is not open-vocabulary inference.

Partial observation is simulated by erasing 25% or 50% of subject phase coordinates before querying. Metrics include raw top-1 accuracy, coverage and selective accuracy. This measures graceful retrieval under missing input, not lossless reconstruction of arbitrary absent source data.

## Layouts and execution

2D and 6D layouts are tested with the same number of complex samples for each graph size:

| Graph entities | Samples | 2D shape | 6D shape |
|---:|---:|---:|---:|
| 128 | 4,096 | 64×64 | 4×4×4×4×4×4 |
| 512 | 8,192 | 64×128 | 4×4×4×4×4×2 |
| 2,048 | 16,384 | 128×128 | 8×8×4×4×4×4 |

Four CPU workers execute two deterministic seeds on x86-64 and ARM64. The aggregator compares discrete outcomes across architectures and emits JSON and Markdown.

## Run locally

~~~bash
python -m pip install numpy==2.2.6
python experiments/projection_conflict_pil004/test_projection_conflict_lab.py
python experiments/projection_conflict_pil004/projection_conflict_lab.py --shard-index 0 --arch x86_64 --output-dir pil004-results
python experiments/projection_conflict_pil004/aggregate_pil004_reports.py --input-dir pil004-results --output-dir pil004-summary
~~~

## Limits

Synthetic entity codes, graph permutations and relation labels are used. The candidate entity vocabulary is supplied to the decoder. The conflict channel flags a conflicting key; it does not resolve truth. The local butterfly is a digital unitary operator, not a physical photonic network.
