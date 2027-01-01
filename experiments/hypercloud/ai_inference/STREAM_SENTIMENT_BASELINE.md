# Streaming sentiment baseline

A small deterministic, standard-library-only fixture for testing the HyperCloud agents' first collaborative programming proposal.

Run from the repository root:

```bash
python -m experiments.hypercloud.ai_inference.stream_sentiment path/to/input.txt > results.jsonl
python -m unittest experiments.hypercloud.test_ai_agent_collaboration -v
```

The utility reads fixed-size character chunks and bounds its carry buffer by splitting oversized unpunctuated text into fragments. It emits one JSON object per sentence (or bounded fragment). The built-in lexicon is intentionally tiny and illustrative; this is not VADER, a trained classifier, or production sentiment analysis. It uses no pandas, Docker, network access, or third-party packages.

The benchmark target proposed by the agents (300 MB in 45 seconds with a 140 MB peak-RSS ceiling) is not assumed. Benchmark only after correctness tests, record host details and actual peak RSS, and distinguish Python-process RSS from system-wide memory.
