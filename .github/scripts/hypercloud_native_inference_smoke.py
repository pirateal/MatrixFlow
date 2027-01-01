#!/usr/bin/env python3
"""Run a real GGUF inference through the HyperCloud replica gateway."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, time
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

from ai_inference.model_manifest import verify_artifact
from ai_inference.replica_gateway import ReplicaGateway

MODEL_SHA256 = "9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14"
MODEL_REVISION = "f9184d8b4c371cb52af5b8cb3d38e55e3cf0f4a0"
MODEL_ID = "qwen3-0.6b-q4km"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", default="runner-report")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    model = Path(args.model)
    if not model.is_file():
        raise SystemExit("model file is missing")
    version_output = subprocess.check_output(
        [args.server, "--version"], text=True, stderr=subprocess.STDOUT
    )
    # llama.cpp emits a multi-line version banner; manifests require one printable line.
    runtime_version = next(
        (line.strip() for line in version_output.splitlines() if line.strip()),
        "llama.cpp version unavailable",
    )[:128]
    template = "<|im_start|>{role}\\n{content}<|im_end|>\\n"
    manifest = {
        "schema_version": 1, "model_id": MODEL_ID,
        "source_repo": "bartowski/Qwen_Qwen3-0.6B-GGUF",
        "revision": MODEL_REVISION, "model_format": "gguf", "quantization": "Q4_K_M",
        "sha256": MODEL_SHA256, "size_bytes": model.stat().st_size,
        "runtime": "llama.cpp", "runtime_version": runtime_version,
        "tokenizer": "Qwen/Qwen3-0.6B",
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "context_length": 2048, "memory_bytes": 1024**3,
        "architectures": ["x86_64", "aarch64"], "license": "Apache-2.0",
        "runtime_features": ["cpu", "openai-compatible-chat"],
    }
    verified = verify_artifact(str(model), manifest)
    arch = platform.machine().lower()
    arch = {"amd64":"x86_64", "arm64":"aarch64"}.get(arch, arch)
    if arch not in ("x86_64", "aarch64"):
        raise SystemExit("unsupported host architecture: " + arch)
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:")):
            k, v = line.split(":", 1); mem[k] = int(v.split()[0]) * 1024

    log = (out / "llama-server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen([
        args.server, "--model", str(model.resolve()), "--host", "127.0.0.1",
        "--port", str(args.port), "--alias", MODEL_ID, "--ctx-size", "2048",
        "--threads", str(min(4, os.cpu_count() or 1)), "--parallel", "1",
        "--jinja", "--reasoning-format", "none", "--metrics",
    ], stdout=log, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{args.port}"
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("llama-server exited during model load")
            try:
                with urlopen(base + "/health", timeout=3) as response:
                    if response.status == 200: break
            except (URLError, TimeoutError, OSError):
                time.sleep(2)
        else:
            raise TimeoutError("llama-server did not become healthy within 10 minutes")

        free = mem.get("MemAvailable", 0)
        replica = {
            "worker_id": "hypercloud-" + arch, "model_id": MODEL_ID,
            "model_sha256": MODEL_SHA256, "runtime": "llama.cpp",
            "runtime_version": runtime_version, "architecture": arch,
            "state": "ready", "free_memory_bytes": free,
            "active_requests": 0, "max_concurrency": 1,
            "decode_tokens_per_second": 0.0,
        }
        gateway = ReplicaGateway(manifest, timeout_seconds=600)
        request = {
            "model": MODEL_ID,
            "messages": [
                {"role":"system","content":"You are a concise technical assistant. Answer plainly."},
                {"role":"user","content":"Explain in three short sentences how a HyperCloud worker can run a local language model and report its token generation speed."},
            ],
            "max_tokens": 64, "temperature": 0.0,
        }
        started = time.monotonic()
        result = gateway.chat(request, [replica], {replica["worker_id"]:base})
        wall = time.monotonic() - started
        response = result["response"]
        choices = response.get("choices") or []
        text = choices[0].get("message", {}).get("content", "") if choices else ""
        timings = response.get("timings") or {}
        decode_rate = timings.get("predicted_per_second")
        prompt_rate = timings.get("prompt_per_second")
        generated = timings.get("predicted_n")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("model returned no generated assistant text")
        if not isinstance(decode_rate, (int, float)) or decode_rate <= 0:
            raise RuntimeError("llama.cpp response did not include a valid predicted_per_second timing")
        report = {
            "result":"PASS", "mode":"single native HyperCloud worker through ReplicaGateway",
            "worker_id":replica["worker_id"], "architecture":arch,
            "logical_cpus":os.cpu_count(), "memory":mem,
            "model":{**verified, "quantization":"Q4_K_M", "runtime":"llama.cpp",
                     "runtime_version":runtime_version},
            "gateway_routing":result["routing"],
            "inference":{
                "wall_seconds":round(wall,3), "prompt_tokens_per_second":prompt_rate,
                "generation_tokens_per_second":decode_rate,
                "generated_tokens":generated, "completion_tokens":response.get("usage",{}).get("completion_tokens"),
                "assistant_text":text[:2000],
            },
            "qualification":"Real model output returned through HyperCloud ReplicaGateway after SHA-256 artifact verification. Single-worker baseline only; not distributed speedup.",
        }
        (out/"inference.json").write_text(json.dumps(report,indent=2,sort_keys=True))
        print("HYPERCLOUD_NATIVE_INFERENCE_PASS " + json.dumps(report,sort_keys=True),flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
        log.close()

if __name__ == "__main__":
    main()
