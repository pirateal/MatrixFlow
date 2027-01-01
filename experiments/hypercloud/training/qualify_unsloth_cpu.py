#!/usr/bin/env python3
"""CPU-only Unsloth integration qualification for HyperCloud workers.

This deliberately does not request CUDA or download a production model.
It verifies package/API availability and a small CPU optimization/checkpoint
path that HyperCloud can use around a future Unsloth fine-tuning job.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
from pathlib import Path


def main() -> int:
    stage = os.environ.get("HYPERCLOUD_UNSLOTH_STAGE", "all")
    report: dict[str, object] = {
        "stage": stage,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cuda_forbidden": True,
    }

    import torch

    if torch.cuda.is_available():
        raise RuntimeError("CPU qualification unexpectedly detected CUDA")
    report["torch_version"] = torch.__version__
    report["cuda_available"] = torch.cuda.is_available()

    if stage == "import":
        import unsloth
        from unsloth import FastLanguageModel

        report["unsloth_version"] = getattr(unsloth, "__version__", "unknown")
        report["fast_language_model_api"] = callable(
            getattr(FastLanguageModel, "from_pretrained", None)
        )
        if not report["fast_language_model_api"]:
            raise RuntimeError("FastLanguageModel.from_pretrained is unavailable")
    elif stage == "train":
        # A small deterministic CPU training substrate check. This tests the
        # worker's PyTorch/optimizer/checkpoint path, not Unsloth model fine-tuning.
        torch.manual_seed(7)
        x = torch.arange(32, dtype=torch.float32).reshape(-1, 1) / 31.0
        y = 2.5 * x + 0.75
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        losses = []
        for _ in range(80):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if not losses[-1] < losses[0]:
            raise RuntimeError("CPU training loss did not decrease")
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "worker-checkpoint.pt"
            torch.save(
                {"model": model.state_dict(), "step": 80, "loss": losses[-1]},
                checkpoint,
            )
            restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if restored["step"] != 80:
                raise RuntimeError("Checkpoint round-trip failed")
            report["checkpoint_bytes"] = checkpoint.stat().st_size
        report["initial_loss"] = losses[0]
        report["final_loss"] = losses[-1]
        report["optimizer_steps"] = 80
    else:
        raise ValueError(f"Unknown qualification stage: {stage}")

    report["result"] = "PASS"
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
