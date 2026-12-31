from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping


def vision_model_spec(environment: Mapping[str, str] | None = None) -> tuple[str, str, bool]:
    """Resolve a generic baseline or a provisioned custom detector checkpoint.

    The custom checkpoint is never downloaded or inferred from a URL. It must be a
    local file supplied by the worker job or operator.
    """
    values = os.environ if environment is None else environment
    configured = str(values.get("MF_FABRIC_VISION_WEIGHTS", "") or "").strip()
    if not configured:
        return "yolov8n.pt", "yolov8n", False
    path = Path(configured).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            "MF_FABRIC_VISION_WEIGHTS is set but does not point to a local model file"
        )
    label = str(values.get("MF_FABRIC_VISION_MODEL_NAME", "") or path.stem).strip()
    if not label:
        label = path.stem
    return str(path.resolve()), label[:80], True
