# MatrixFlow agent harness compatibility qualification

This experiment compares two general-purpose agent frameworks against the same OpenAI-compatible local model endpoint:

- **smolagents** using `OpenAIModel` + `ToolCallingAgent`
- **PydanticAI** using `OpenAIChatModel` + `OpenAICompatibleProvider`

## Initial model targets

1. Qwen3.5 4B through Ollama's OpenAI-compatible `/v1` API.
2. Neutrino-2 through Fermion's OpenAI-compatible `/v1` API.

Both tests execute a bounded three-tool task: calculate the exact sum of squares from 1 through 1000, write a JSON artifact, then read it back. The independent verifier checks the actual file and confirms that all three tools ran. This distinguishes installation/API success from real agent execution.

## Safety and runtime bounds

- The agent tools only permit simple filenames inside an isolated workspace.
- The calculator accepts only integers from 1 to 10,000.
- Each individual harness task has a 7- or 9-minute timeout.
- Qwen model pull is capped at 12 minutes.
- GitHub jobs have hard timeouts.
- No repository files are edited by the agents; only generated workspace artifacts are touched.

## Interpretation

A pass means the model and harness completed a real multi-tool task. A failure should be diagnosed from the uploaded result JSON and server logs; it does not automatically mean the model is incapable. The two frameworks are evaluated independently so one failure does not suppress the other.

The tested model inventory is retained in the MatrixFlow qualification notes. Future endpoints can reuse `run_harness_smoke.py` by setting `HARNESS`, `MODEL_ID`, `OPENAI_BASE_URL`, and `OPENAI_API_KEY`.

## References

- smolagents OpenAI-compatible model support: https://huggingface.co/docs/smolagents/reference/models
- PydanticAI OpenAI-compatible providers: https://pydantic.dev/docs/ai/models/compatible-apis/
