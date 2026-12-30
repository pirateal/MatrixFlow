#!/usr/bin/env python3
"""Download one artifact from the current GitHub Actions run using its token."""
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, tempfile, urllib.request, zipfile

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repository",required=True)
    ap.add_argument("--run-id",required=True)
    ap.add_argument("--name",required=True)
    ap.add_argument("--destination",required=True)
    args=ap.parse_args()
    token=os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token: raise SystemExit("GH_TOKEN is not set")
    api=f"https://api.github.com/repos/{args.repository}/actions/runs/{args.run_id}/artifacts?per_page=100"
    req=urllib.request.Request(api,headers={"Authorization":f"Bearer {token}","Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28","User-Agent":"MatrixFlow-runner"})
    with urllib.request.urlopen(req,timeout=30) as response:
        data=json.load(response)
    item=next((a for a in data.get("artifacts",[]) if a.get("name")==args.name and not a.get("expired")),None)
    if item is None: raise SystemExit(3)
    destination=pathlib.Path(args.destination)
    destination.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix="mf-artifact-",suffix=".zip")
    os.close(fd)
    try:
        subprocess.run(["curl","-fsSL","--retry","2","--retry-delay","1",
                        "-H",f"Authorization: Bearer {token}",
                        "-H","Accept: application/vnd.github+json",
                        item["archive_download_url"],"-o",tmp],check=True,timeout=120)
        root=destination.resolve()
        with zipfile.ZipFile(tmp) as archive:
            for info in archive.infolist():
                target=(destination/info.filename).resolve()
                if target != root and root not in target.parents:
                    raise RuntimeError(f"unsafe artifact path: {info.filename}")
            archive.extractall(destination)
    finally:
        try: os.unlink(tmp)
        except FileNotFoundError: pass

if __name__=="__main__": main()
