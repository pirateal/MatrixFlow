#!/usr/bin/env python3
"""Install and qualify one bounded AI service profile on a MatrixFlow runner.

This is a qualification harness, not a public API gateway. Services bind to
loopback only; reports contain versions and test outcomes, never credentials.
"""
from __future__ import annotations
import argparse, base64, json, os, platform, shutil, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

PROFILES = {
 "llm-qwen": {"kind":"llm","model":"qwen2.5:1.5b","runtime":"ollama"},
 "llm-gemma": {"kind":"llm","model":"gemma3:1b","runtime":"ollama"},
 "llm-code": {"kind":"llm","model":"qwen2.5-coder:1.5b","runtime":"ollama"},
 "stt": {"kind":"speech-to-text","model":"Systran/faster-whisper-tiny.en","runtime":"faster-whisper"},
 "tts": {"kind":"text-to-speech","model":"en_US-lessac-medium","runtime":"piper"},
 "vision": {"kind":"image-understanding","model":"moondream","runtime":"ollama"},
 "image": {"kind":"image-generation","model":"segmind/tiny-sd","runtime":"diffusers"},
 "agent": {"kind":"agent-llm","model":"qwen2.5:0.5b","runtime":"ollama"},
}

def run(cmd, timeout=900):
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=timeout, check=True).stdout[-4000:]

def tiny_png():
    width=height=16
    rows=[]
    for y in range(height):
        row=bytearray([0])
        for x in range(width):
            row.extend((30, 120 + (x*5)%100, 210))
        rows.append(bytes(row))
    def chunk(kind, data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data)&0xffffffff)
    return (b"\\x89PNG\\r\\n\\x1a\\n"+
            chunk(b"IHDR",struct.pack(">IIBBBBB",width,height,8,2,0,0,0))+
            chunk(b"IDAT",zlib.compress(b"".join(rows)))+chunk(b"IEND",b""))

def ollama_qualify(model, vision=False):
    if not shutil.which("ollama"):
        run(["bash","-lc","curl -fsSL https://ollama.com/install.sh | sh"],timeout=300)
    env=os.environ.copy(); env["OLLAMA_HOST"]="127.0.0.1:11434"
    log=open(os.environ.get("RUNNER_TEMP","/tmp")+"/ollama-service.log","w")
    proc=subprocess.Popen(["ollama","serve"],env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline=time.time()+90
        while time.time()<deadline:
            try:
                with urllib.request.urlopen("http://127.0.0.1:11434/api/version",timeout=2) as r:
                    version=json.load(r).get("version"); break
            except Exception: time.sleep(2)
        else: raise TimeoutError("Ollama did not become healthy")
        run(["ollama","pull",model],timeout=1200)
        body={"model":model,"prompt":"Reply with exactly: MATRIXFLOW_READY","stream":False,
              "options":{"num_predict":24}}
        if vision:
            body={"model":model,"prompt":"Describe the main colour in this test image in a few words.",
                  "images":[base64.b64encode(tiny_png()).decode("ascii")],"stream":False,
                  "options":{"num_predict":40}}
        payload=json.dumps(body).encode()
        req=urllib.request.Request("http://127.0.0.1:11434/api/generate",data=payload,
                                   headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=180) as r: result=json.load(r)
        text=result.get("response","").strip()
        if not text: raise RuntimeError("Ollama returned an empty completion")
        return {"runtime_version":version,"model":model,"smoke_test":"passed",
                "test_type":"image-prompt" if vision else "text-generation",
                "sample":text[:100]},proc
    except Exception:
        proc.terminate(); raise

def qualify(profile):
    if profile["runtime"]=="ollama":
        data,proc=ollama_qualify(profile["model"],vision=profile["kind"]=="image-understanding")
        return data,proc
    if profile["runtime"]=="faster-whisper":
        run([sys.executable,"-m","pip","install","--user","faster-whisper"],timeout=600)
        from faster_whisper import WhisperModel
        model=WhisperModel("tiny.en",device="cpu",compute_type="int8")
        # Run an actual decode against a generated 0.25s silence clip.
        import wave, tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            with wave.open(f.name,"wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0\0"*4000)
            list(model.transcribe(f.name,beam_size=1)[0])
        return {"runtime_version":"faster-whisper","model":"tiny.en","smoke_test":"passed"},None
    if profile["runtime"]=="piper":
        run([sys.executable,"-m","pip","install","--user","piper-tts"],timeout=600)
        cli=shutil.which("piper") or str(Path.home()/".local/bin/piper")
        if not Path(cli).exists(): raise RuntimeError("Piper CLI not found after installation")
        voice=Path(os.environ.get("RUNNER_TEMP","/tmp"))/"en_US-lessac-medium.onnx"
        config=Path(str(voice)+".json")
        base="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/"
        urllib.request.urlretrieve(base+"en_US-lessac-medium.onnx",voice)
        urllib.request.urlretrieve(base+"en_US-lessac-medium.onnx.json",config)
        wav=Path(os.environ.get("RUNNER_TEMP","/tmp"))/"piper-smoke.wav"
        subprocess.run([cli,"--model",str(voice),"--output_file",str(wav)],
                       input="MatrixFlow speech synthesis is ready.",text=True,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120,check=True)
        if not wav.exists() or wav.stat().st_size<1000: raise RuntimeError("Piper generated no usable WAV output")
        return {"runtime_version":"piper-tts","model":profile["model"],
                "smoke_test":"passed","wav_bytes":wav.stat().st_size},None
    if profile["runtime"]=="diffusers":
        run([sys.executable,"-m","pip","install","--user","diffusers","transformers","accelerate","safetensors"],timeout=900)
        import torch
        from diffusers import DiffusionPipeline
        pipe=DiffusionPipeline.from_pretrained(profile["model"],torch_dtype=torch.float32)
        pipe.to("cpu")
        image=pipe("a small blue geometric crystalline computer chip",num_inference_steps=2,
                   guidance_scale=0.0).images[0]
        out=Path(os.environ.get("RUNNER_TEMP","/tmp"))/"matrixflow-image-smoke.png"
        image.save(out)
        return {"runtime_version":getattr(torch,"__version__","unknown"),"model":profile["model"],
                "smoke_test":"passed","image_bytes":out.stat().st_size},None
    raise ValueError("unknown runtime")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker",required=True); p.add_argument("--profile",choices=PROFILES,required=True)
    p.add_argument("--report",default="service-report.json"); a=p.parse_args()
    profile=PROFILES[a.profile]; proc=None
    report={"worker_id":a.worker,"profile":a.profile,"kind":profile["kind"],
            "architecture":platform.machine(),"python":platform.python_version(),
            "started_at":time.time(),"status":"failed"}
    try:
        result,proc=qualify(profile)
        report.update(result); report["status"]="passed"
    except Exception as exc:
        report["error"]=f"{type(exc).__name__}: {str(exc)[:500]}"
        raise
    finally:
        report["finished_at"]=time.time()
        Path(a.report).write_text(json.dumps(report,indent=2)+"\n")
        print("MATRIXFLOW_AI_SERVICE_REPORT "+json.dumps(report,sort_keys=True),flush=True)
        # Ollama is kept alive for the duration of the job; Actions cleanup terminates it.
        if proc is not None and os.getenv("MATRIXFLOW_KEEP_SERVICE")!="1": proc.terminate()

if __name__=="__main__": main()
