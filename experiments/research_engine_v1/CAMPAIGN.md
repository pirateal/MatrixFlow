# Automated campaign

The scheduled campaign runs daily at 03:17 UTC and can also be started manually from GitHub Actions.

Default workload:
- 100 deterministic seeds across five lattice shapes (including unequal and six-dimensional layouts).
- FP4 nibble round-trip tests at six payload sizes.
- Five matrix sizes, four tile sizes, and five timing repetitions per configuration.
- JSON, JSONL, CSV, and Markdown outputs retained as a 90-day Actions artifact.

Optional environment controls:
- \`MF_CAMPAIGN_SEEDS\` changes seeds per shape.
- \`MF_BENCH_REPEATS\` changes timing repetitions.

Passing means the tested invariants and exact modulo-16 arithmetic comparisons passed. It does not establish invertibility, compression, or acceleration. Compare timing only across equivalent hosts and repeated runs.
