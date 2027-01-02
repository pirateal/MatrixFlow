# MatrixFlow Autonomous AI Capability Lab

This experiment evaluates four local language models on independent CPU-only GitHub Actions runners.

## Test contract

Each model must use the local Ollama tool-calling API to:
1. Generate a Python program that computes the sum of squares from 1 through 1000.
2. Execute the generated program through the provided restricted Python tool.
3. Search the live Wikipedia MediaWiki API for "Python programming language".
4. Write a summary containing the independently verified numeric result and the exact first search-result title.

The harness independently checks generated files, program output, JSON result, search response, summary contents, tool-call trace, and Ollama's reported processor placement.

## Models

- Qwen 3.5 4B
- Gemma 3 1B
- Qwen 2.5 Coder 3B
- SmolLM2 1.7B

All model inference is local to each runner. GPU visibility is disabled, and the run records CPU, memory, cgroup, disk, and Ollama processor information.

## Interpretation

A model passes only if every required artifact and tool operation is independently verified. Inference speed is reported separately from task correctness. A failed run remains useful evidence and must not be relabelled as a pass.
