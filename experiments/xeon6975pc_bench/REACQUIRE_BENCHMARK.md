# Trigger the MatrixFlow 6975P-C cache/FP4 benchmark cohort

To start one benchmark cohort from this branch, update this file with a new run note and commit it to matrixflow-cache-hunter-v1.

The benchmark workflow watches this marker path. It will search for exact Intel Xeon 6975P-C / 480 MiB L3 candidates, run the local cache/FP4 suite on exact matches, upload per-node reports, and retain tested matches for the selected hold period.

Do not edit this marker unless you intend to consume up to 20 concurrent GitHub-hosted runner slots for the benchmark.
