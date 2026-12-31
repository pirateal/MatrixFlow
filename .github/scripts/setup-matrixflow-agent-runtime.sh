#!/usr/bin/env bash
# Install a runner-local CPU Ollama model and OpenCode. No project secrets required.
set -euo pipefail
WRITE_SCOPE="${1:?usage: setup-agent-runtime.sh WRITE_SCOPE}"
MODEL="${MATRIXFLOW_AGENT_MODEL:-maternion/ling-3.0-tiny:8b}"
mkdir -p "$RUNNER_TEMP/matrixflow-agent-runtime" .opencode

{
  echo "OLLAMA_HOST=127.0.0.1:11434"
  echo "OLLAMA_MODELS=$HOME/.ollama/models"
  echo "OLLAMA_NUM_PARALLEL=1"
  echo "OLLAMA_MAX_LOADED_MODELS=1"
  echo "OLLAMA_MAX_QUEUE=2"
  echo "OLLAMA_KEEP_ALIVE=5m"
  echo "OLLAMA_FLASH_ATTENTION=0"
  echo "GGML_CPU_DISABLE_FUSION=1"
  echo "OLLAMA_LLM_LIBRARY=cpu"
  echo "LLAMA_ARG_FIT=off"
  echo "OLLAMA_CONTEXT_LENGTH=8192"
  echo "OLLAMA_DEBUG=1"
} >> "$GITHUB_ENV"

export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MODELS="$HOME/.ollama/models"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_MAX_QUEUE=2
export OLLAMA_KEEP_ALIVE=5m
export OLLAMA_FLASH_ATTENTION=0
export GGML_CPU_DISABLE_FUSION=1
export OLLAMA_LLM_LIBRARY=cpu
export LLAMA_ARG_FIT=off
export OLLAMA_CONTEXT_LENGTH=8192
export OLLAMA_DEBUG=1

curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl stop ollama || true
sudo systemctl disable ollama || true

# Some hosted Intel VMs expose AMX but the Ollama AMX backend can fail in
# llama.cpp graph scheduling. Keep the proven portable CPU backend.
if grep -qw amx_tile /proc/cpuinfo; then
  backend=/usr/local/lib/ollama/libggml-cpu-sapphirerapids.so
  if [ -f "$backend" ]; then
    sudo mv "$backend" "$backend.matrixflow-disabled"
  fi
fi

ollama serve > "$RUNNER_TEMP/matrixflow-agent-runtime/ollama.log" 2>&1 &
echo "$!" > "$RUNNER_TEMP/matrixflow-agent-runtime/ollama.pid"
for i in $(seq 1 90); do
  if curl -fsS "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$(cat "$RUNNER_TEMP/matrixflow-agent-runtime/ollama.pid")" 2>/dev/null; then
    cat "$RUNNER_TEMP/matrixflow-agent-runtime/ollama.log"
    exit 1
  fi
  sleep 2
done
curl -fsS "$OLLAMA_HOST/api/tags" >/dev/null
ollama pull "$MODEL"
ollama cp "$MODEL" matrixflow-agent
ollama show matrixflow-agent >/dev/null

# Verify that this runner can actually generate a response before OpenCode starts.
curl -fsS --max-time 300 "$OLLAMA_HOST/api/generate" \
  -H 'Content-Type: application/json' \
  -d '{"model":"matrixflow-agent","prompt":"Reply with exactly MATRIXFLOW_MODEL_READY","stream":false,"options":{"num_ctx":4096,"num_predict":32,"temperature":0}}' \
  -o "$RUNNER_TEMP/matrixflow-agent-runtime/model-smoke.json"
python3 - "$RUNNER_TEMP/matrixflow-agent-runtime/model-smoke.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
assert "MATRIXFLOW_MODEL_READY" in data.get("response", ""), data
print("MATRIXFLOW_MODEL_INFERENCE_PASS:", data["response"].strip())
PY

curl -fsSL https://opencode.ai/install | bash
echo "$HOME/.opencode/bin" >> "$GITHUB_PATH"
export PATH="$HOME/.opencode/bin:$PATH"
opencode --version | tee "$RUNNER_TEMP/matrixflow-agent-runtime/opencode-version.txt"

python3 - "$WRITE_SCOPE" <<'PY'
import json, pathlib, sys
scope = sys.argv[1]
config = {
  "$schema": "https://opencode.ai/config.json",
  "model": "ollama/matrixflow-agent",
  "provider": {
    "ollama": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Ollama",
      "options": {"baseURL": "http://127.0.0.1:11434/v1"},
      "models": {
        "matrixflow-agent": {
          "name": "MatrixFlow Ling 8B",
          "tool_call": True,
          "limit": {"context": 8192, "output": 2048}
        }
      }
    }
  },
  "tools": {
    "bash": True, "read": True, "write": True, "edit": True,
    "glob": True, "grep": True, "task": False,
    "todowrite": False, "webfetch": False, "skill": False
  },
  "permission": {
    "*": "deny",
    "read": "allow",
    "glob": "allow",
    "grep": "allow",
    "bash": {"*": "deny", "python3 *": "allow", "npm *": "allow", "node *": "allow"}
  },
  "agents": {
    "matrixflow": {
      "mode": "primary",
      "description": "MatrixFlow specialist engineering agent with bounded workspace writes",
      "system": (
        "You are a careful MatrixFlow engineering agent. Use actual OpenCode read, write, edit and shell tools. "
        "Never invent tool calls or claim a command ran without its result. Read your assigned task file before working. "
        "Write only under your assigned deliverables directory. Do not edit repository source, workflows, or existing docs. "
        "Use shell only for python3, npm or node commands. Run the requested tests/build and record exact outcomes in REPORT.md. "
        "Do not expose environment variables, credentials or tokens. Distinguish measured results from assumptions."
      ),
      "steps": 16,
      "tools": {
        "bash": True, "read": True, "write": True, "edit": True,
        "glob": True, "grep": True, "task": False,
        "todowrite": False, "webfetch": False, "skill": False
      },
      "permissions": [
        {"action": "*", "resource": "*", "effect": "deny"},
        {"action": "read", "resource": "**", "effect": "allow"},
        {"action": "glob", "resource": "**", "effect": "allow"},
        {"action": "grep", "resource": "**", "effect": "allow"},
        {"action": "write", "resource": scope, "effect": "allow"},
        {"action": "edit", "resource": scope, "effect": "allow"},
        {"action": "shell", "resource": "python3 *", "effect": "allow"},
        {"action": "shell", "resource": "npm *", "effect": "allow"},
        {"action": "shell", "resource": "node *", "effect": "allow"}
      ]
    }
  }
}
pathlib.Path(".opencode/opencode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY
python3 -m json.tool .opencode/opencode.json >/dev/null
cp "$RUNNER_TEMP/matrixflow-agent-runtime/model-smoke.json" "$RUNNER_TEMP/matrixflow-agent-runtime/model-smoke.json"
