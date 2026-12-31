"""Protocol and local-record helpers for the MatrixFlow operator console."""
from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit


def normalize_endpoint(value: str) -> str:
    """Accept a Cloudflare HTTPS URL or WSS URL and return a validated WSS URL."""
    value = str(value or "").strip()
    if not value:
        raise ValueError("Enter the session endpoint.")
    parts = urlsplit(value)
    scheme = "wss" if parts.scheme.lower() in {"https", "wss"} else ""
    if not scheme or not parts.netloc or parts.username or parts.password:
        raise ValueError("Endpoint must be a complete https:// or wss:// URL.")
    if parts.fragment:
        raise ValueError("Endpoint must not contain a URL fragment.")
    return urlunsplit((scheme, parts.netloc, parts.path, parts.query, ""))


def module_rows(status: dict) -> list[dict]:
    modules = status.get("modules") or {}
    rows = []
    for role, info in sorted(modules.items()):
        info = info if isinstance(info, dict) else {}
        ready = bool(info.get("ready"))
        connected = bool(info.get("connected", ready))
        state = "READY" if ready else "CONNECTED" if connected else "OFFLINE"
        rows.append({
            "role": str(role),
            "model": (
                f"{info.get('model') or 'not reported'} "
                f"(primary {int(info.get('primary_ready', 0))} / standby {int(info.get('standby_ready', 0))})"
                if "primary_ready" in info else str(info.get("model") or "not reported")
            ),
            "state": state,
            "last_seen": info.get("last_seen"),
            "capabilities": ", ".join(
                str(item)[:80] for item in info.get("capabilities", [])[:12]
            ) or "not reported",
        })
    return rows


def object_row(obj: dict) -> tuple[str, ...]:
    centre = obj.get("screen_center") or obj.get("normalized_center") or []
    confidence = obj.get("confidence", 0.0)
    try:
        confidence_text = f"{float(confidence):.3f}"
    except (TypeError, ValueError):
        confidence_text = "—"
    return (
        str(obj.get("track_id") or obj.get("object_id") or "—"),
        str(obj.get("class") or "unknown"),
        confidence_text,
        str(obj.get("relative_region") or "—"),
        ", ".join(str(value) for value in centre),
        str(obj.get("motion") or "—"),
        str(obj.get("track_age_frames") or "—"),
    )


def feedback_record(session_id: str, frame: dict, outcome: str, note: str) -> dict:
    payload = frame or {}
    return {
        "type": "operator_feedback",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "frame_id": payload.get("frame_id"),
        "outcome": outcome,
        "note": str(note).strip(),
        "goal": payload.get("goal", ""),
        "scene_summary": payload.get("summary", ""),
        "objects": payload.get("objects", []),
        "source": "human_operator",
        "effect": "local_annotation_only",
    }


def redact_endpoint(message: object, endpoint: str) -> str:
    result = str(message)
    if endpoint:
        result = result.replace(endpoint, "<session-endpoint>")
    return result
