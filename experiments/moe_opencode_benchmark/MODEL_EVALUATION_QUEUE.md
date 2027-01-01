# MatrixFlow CPU model evaluation queue

All model runs are CPU-only on GitHub-hosted Ubuntu 24.04 runners. The benchmark rejects runners above the 16-GB-class memory envelope, records actual memory use, prompt processing and generated tokens/second, and attempts a real OpenCode tool call. A model is not considered OpenCode-compatible merely because its HTTP endpoint responds.

## Coding / MoE queue

| Model | Candidate quantization | Reason | Status |
|---|---:|---|---|
| DeepSeek-V2-Lite-Chat 16B | Q4_K_M | Larger MoE baseline | Existing benchmark matrix |
| LFM2.5-8B-A1B | Q4_K_M | 1B-class active experts; compact agent candidate | Existing benchmark matrix |
| Qwen1.5-MoE-A2.7B-Chat | Q3_K_M | Small MoE baseline | Existing benchmark matrix |
| LFM2.5-24B-A2B | Q2_K_L (9.54 GB published GGUF) | 24B total / 2.45B active; larger reasoning-agent candidate | Added to benchmark matrix |
| DeepSeek-Coder-V2-Lite-Instruct | Q4_K_M (10.4 GB published GGUF) | 16B MoE coding-specialist candidate | Added to benchmark matrix |
| Strata Eco | Ollama package, 5.1 GB published | Advertises image input and direct OpenCode launch | Separate Ollama + OpenCode compatibility job; architecture unverified |

LFM2.5-24B-A2B is a genuine MoE with 24B total and 2.45B active parameters. Its Q2_K_L GGUF is published at approximately 9.54 GB, which is the safer starting point for a 16-GB host; Q4 is about 13.6 GB and may leave too little runtime/context headroom. DeepSeek-Coder-V2-Lite is a 16B MoE and its Q4_K_M GGUF is about 10.4 GB. Both are candidates, not assumed successes.

## Multimodal queue

| Model | Modalities to test | Why |
|---|---|---|
| Gemma 4 E2B | Image + audio | Small, documented llama.cpp path; good first all-round multimodal CPU test |
| Qwen2.5-Omni 3B | Image + audio | Small unified multimodal model, Q4_K_M about 2.1 GB |
| SmolVLM2 256M Video | Video frames | Small dedicated video-input smoke test |
| Strata Eco | Image | Ollama listing advertises text + image; test through its Ollama runtime |

The multimodal workflow creates synthetic image, audio and video fixtures and submits them through llama.cpp's OpenAI-compatible chat endpoint. Audio/video steps are marked separately so an unsupported modality does not erase a successful image or text result. The workflow records model files, projector files, runtime memory, and answers for inspection.

## Evaluation rules

1. Keep CPU inference explicit: no GPU layers; record runner CPU and memory.
2. Record exact repository, GGUF file, quantization, model metadata and license.
3. Keep prompt processing and generation throughput separate.
4. Record peak/process memory where available and system memory after load.
5. OpenCode pass requires an actual file created by a model-invoked shell tool.
6. Multimodal pass requires recovery of a known synthetic fixture signal, not merely a successful HTTP response.
7. Preserve failures and logs as artifacts; do not silently replace unavailable models or quantizations.
8. All work stays on `matrixflow-moe-opencode-benchmark-v1`; `main` is untouched.

## References

- Strata Eco Ollama listing: https://ollama.com/vaultbox/strata
- OpenCode Ollama provider: https://opencode.ai/docs/providers
- llama.cpp multimodal support: https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md
- LFM2.5-24B-A2B model: https://huggingface.co/LiquidAI/LFM2.5-24B-A2B
- LFM2.5-24B-A2B GGUF: https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF
- DeepSeek-Coder-V2-Lite GGUF: https://huggingface.co/lmstudio-community/DeepSeek-Coder-V2-Lite-Instruct-GGUF
- Qwen2.5-Omni GGUF: https://huggingface.co/ggml-org/Qwen2.5-Omni-3B-GGUF
