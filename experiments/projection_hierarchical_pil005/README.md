# PIL-005 — Hierarchical Projection Memory

PIL-005 tests a source-cluster router, local projection fields, and a compact cross-cluster escape index. It compares 8, 16, 32 and 64 clusters at the same architecture-specific memory budget as a flat global projection field.

The model is a CPU-only synthetic graph experiment. It is not physical photonics and does not claim general-purpose reasoning.

## Local execution

~~~bash
python -m pip install numpy==2.2.6
python -m unittest discover -s experiments/projection_hierarchical_pil005 -p 'test_*.py' -v
python experiments/projection_hierarchical_pil005/hierarchical_projection_lab.py --shard-index 0 --arch x86_64 --output-dir pil005-results
python experiments/projection_hierarchical_pil005/aggregate_hierarchical_reports.py --input-dir pil005-results --output-dir pil005-summary
~~~

The aggregator requires four worker reports: x86-64 and ARM64 for each of two deterministic seeds.

See docs/PROJECTION_HIERARCHICAL_PIL005.md for the memory equation and comparison boundaries.
