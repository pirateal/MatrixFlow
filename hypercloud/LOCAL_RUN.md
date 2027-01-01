# Run the first HyperCloud research assistant

This runbook launches the current assistant against a local llama.cpp server. It does not require CUDA or a GPU.

## 1. Install the Python project

From the repository root on an Ubuntu x86-64 or ARM64 host:

```bash
cd hypercloud
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pytest -q
```

## 2. Qualify and obtain a model

First run the resource inventory:

```bash
PYTHONPATH=src python -m hypercloud_ai.resource_probe
```

Choose a Hugging Face model only after checking available RAM, disk, license, model-card requirements, quantization and llama.cpp compatibility. Prefer a small instruct-tuned GGUF model for the first smoke test. Do not assume that a model is CPU-compatible merely because it is hosted on Hugging Face.

The metadata catalogue can be called from Python:

```python
from hypercloud_ai.model_catalogue import search_models
for model in search_models("small instruct GGUF", limit=10):
    print(model["model_id"], model["pipeline_tag"], model["sha"])
```

Pin an exact model revision and verify the downloaded artifact checksum. Model weights and model code are untrusted inputs. Do not enable remote model code execution for the initial deployment.

## 3. Start llama.cpp in CPU-only mode

Install/build a trusted llama.cpp release for the host architecture, then launch its server with an actual local GGUF path:

```bash
llama-server \
  --model /absolute/path/to/model.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --n-gpu-layers 0 \
  --threads 4 \
  --ctx-size 4096 \
  --jinja
```

Adjust threads and context size to measured resources. The critical CPU-only setting is `--n-gpu-layers 0`. Confirm the server log reports CPU execution and that no accelerator layers are offloaded. Keep the server bound to loopback for the first test.

## 4. Launch HyperCloud

In a second terminal:

```bash
cd hypercloud
. .venv/bin/activate
PYTHONPATH=src python -m hypercloud_ai.cli \
  --model-url http://127.0.0.1:8080/v1 \
  --memory ./state/research.sqlite3
```

Try:
- "Explain the difference between a transformer and a mixture-of-experts model."
- "Search Hugging Face for small text-generation models."
- "Save a research note that compares CPU inference and model memory use."
- "Search my research notes for CPU inference."

The assistant currently has three bounded tools: search its research ledger, save a research note, and search public Hugging Face model metadata. It does not execute arbitrary shell commands, install software, download model weights, or change the host.

## 5. Important current limitations

- A real model server and a compatible GGUF model must be installed separately.
- Tool calling depends on the model's chat template and llama.cpp server support; `--jinja` enables template-driven tool formatting but does not guarantee every model supports it.
- The current ledger uses SQLite and basic text search, not semantic/vector retrieval.
- The current experiment module registers bounded experiment proposals; it is not yet a hardened sandbox for executing agent-generated code.
- Do not expose the model server to a public interface. Remote endpoints require an explicit opt-in in the client and must be protected by authenticated private networking.
- Before autonomous code execution, add OS-level isolation, CPU/memory/disk quotas, network egress controls, signed task specifications and audit logs.

## 6. Acceptance test

The first live assistant is qualified when it can:
1. answer through the local CPU-only model;
2. invoke a research-memory tool;
3. invoke public Hugging Face metadata search;
4. save and retrieve a note after restarting the process;
5. run without GPU offload;
6. retain logs and model revision information for the test.
