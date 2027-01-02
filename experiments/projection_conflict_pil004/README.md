# Projection Conflict Lab — PIL-004

CPU-only experiment for conflict-aware local-butterfly projection memory and multi-hop graph composition.

- `projection_conflict_lab.py`: relation fields, separate conflict-marker channel, known/unknown calibration, missing-coordinate queries, and two-, three- and four-hop retrieval over 128/512/2,048-node synthetic graphs.
- `test_projection_conflict_lab.py`: inverse-transform, bind/unbind and graph-pipeline correctness tests.
- `aggregate_pil004_reports.py`: x86-64/ARM64 discrete-outcome validation and report aggregation.

See [PIL-004 methodology](../../docs/PROJECTION_CONFLICT_PIL004.md).
