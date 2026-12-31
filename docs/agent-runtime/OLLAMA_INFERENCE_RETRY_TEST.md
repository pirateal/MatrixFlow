# Ollama inference retry validation

This file records the validation trigger for the four-runner agent collaboration workflow.

The runner setup now:
- limits Ollama to one parallel request and one loaded model;
- uses a 4096-token context for the initial CPU smoke test;
- captures the inference HTTP response and Ollama server log;
- retries model initialisation up to three times, restarting the server between attempts;
- fails the runner if a response does not contain the expected `MODEL_READY` marker.

A successful workflow run must show all four independent agents passing the local inference check, OpenCode tool-use check, and authenticated coordinator collaboration. A successful model pull alone is not sufficient.

This is an experiment on `matrixflow-agent-collaboration-v1`; it does not change `main`.
