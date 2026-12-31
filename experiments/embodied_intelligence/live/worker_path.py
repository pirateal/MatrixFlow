import asyncio
import base64
import io
import json
import os
import random
import urllib.parse
import urllib.request

import websockets

ROLE = os.environ.get("MF_EI_ROLE", "vision")
URL = os.environ["MF_EI_RELAY"]
MAX_CONNECT_ATTEMPTS = int(os.environ.get("MF_EI_CONNECT_ATTEMPTS", "120"))
OIDC_AUDIENCE = "matrixflow-dayz-" + ROLE + "-v1"


def get_oidc_token():
    request_url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    request_token = os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
    separator = "&" if "?" in request_url else "?"
    url = request_url + separator + urllib.parse.urlencode({"audience": OIDC_AUDIENCE})
    req = urllib.request.Request(
        url,
        headers={"Authorization": "Bearer " + request_token, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read())["value"]


def load_model():
    if ROLE != "vision":
        return None
    from ultralytics import YOLO
    print("CONDUCTOR: Loading YOLOv8n vision model before registering worker.", flush=True)
    model = YOLO("yolov8n.pt")
    print("VISION_MODEL_READY=yolov8n", flush=True)
    return model


async def connect_with_retry():
    for attempt in range(1, MAX_CONNECT_ATTEMPTS + 1):
        try:
            print(f"CONNECT_ATTEMPT role={ROLE} attempt={attempt}/{MAX_CONNECT_ATTEMPTS}", flush=True)
            return await websockets.connect(
                URL, max_size=20 * 1024 * 1024, ping_interval=20,
                ping_timeout=20, open_timeout=12, close_timeout=5,
                max_queue=8, compression=None,
            )
        except (OSError, asyncio.TimeoutError, websockets.WebSocketException) as exc:
            delay = min(15.0, 1.5 + attempt * 0.2) + random.uniform(0, 0.8)
            print(f"CONNECT_RETRY role={ROLE} error={type(exc).__name__}: {exc}; retry_in={delay:.1f}s", flush=True)
            await asyncio.sleep(delay)
    raise RuntimeError(f"{ROLE} could not connect after {MAX_CONNECT_ATTEMPTS} attempts")


async def process_message(ws, msg, model):
    if ROLE == "vision" and msg.get("type") == "frame":
        frame_id = msg.get("frame_id")
        await ws.send(json.dumps({"type": "frame_received", "frame_id": frame_id}))
        try:
            from PIL import Image
            raw = base64.b64decode(msg["image"], validate=True)
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            result = model.predict(image, imgsz=640, conf=0.25, verbose=False)[0]
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    detections.append({
                        "label": result.names[int(box.cls[0])],
                        "confidence": round(float(box.conf[0]), 3),
                        "xyxy": [round(float(v), 1) for v in box.xyxy[0].tolist()],
                    })
            await ws.send(json.dumps({
                "type": "detections",
                "payload": {
                    "frame_id": frame_id, "width": image.width,
                    "height": image.height, "detections": detections,
                },
            }))
            print(f"VISION_FRAME_DONE frame={frame_id} detections={len(detections)}", flush=True)
        except Exception as exc:
            await ws.send(json.dumps({
                "type": "frame_error", "frame_id": frame_id,
                "reason": f"{type(exc).__name__}: {exc}"[:300],
            }))
            print(f"VISION_FRAME_ERROR frame={frame_id} error={type(exc).__name__}: {exc}", flush=True)

    elif ROLE == "spatial" and msg.get("type") == "detections":
        p = msg.get("payload") or {}
        try:
            w, h = max(1, int(p.get("width", 1))), max(1, int(p.get("height", 1)))
            objects = []
            for i, detection in enumerate(p.get("detections", [])):
                x1, y1, x2, y2 = detection["xyxy"]
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                horizontal = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "center"
                vertical = "upper" if cy < h / 3 else "lower" if cy > 2 * h / 3 else "middle"
                objects.append({
                    "object_id": f"frame_{p.get('frame_id')}_obj_{i:03d}",
                    "class": detection["label"], "confidence": detection["confidence"],
                    "screen_center": [round(cx, 1), round(cy, 1)],
                    "normalized_center": [round(cx / w, 4), round(cy / h, 4)],
                    "relative_region": horizontal + "_" + vertical,
                    "bbox": detection["xyxy"],
                })
            scene = {
                "frame_id": p.get("frame_id"), "screen_size": [w, h],
                "object_count": len(objects), "objects": objects,
                "summary": f"Detected {len(objects)} visible objects in screen space.",
            }
            await ws.send(json.dumps({"type": "scene_result", "payload": scene}))
            print(f"SPATIAL_FRAME_DONE frame={p.get('frame_id')} objects={len(objects)}", flush=True)
        except Exception as exc:
            await ws.send(json.dumps({
                "type": "frame_error", "frame_id": p.get("frame_id"),
                "reason": f"{type(exc).__name__}: {exc}"[:300],
            }))
            print(f"SPATIAL_FRAME_ERROR frame={p.get('frame_id')} error={type(exc).__name__}: {exc}", flush=True)


async def session(model):
    ws = await connect_with_retry()
    try:
        identity_token = get_oidc_token()
        await ws.send(json.dumps({
            "type": "hello", "protocol": 1, "role": ROLE,
            "client": "matrixflow-worker-v2", "identity_token": identity_token,
        }))
        registration = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
        if registration.get("type") != "registered" or registration.get("role") != ROLE:
            raise RuntimeError(f"Relay rejected authenticated worker handshake: {registration}")
        await ws.send(json.dumps({
            "type": "ready", "protocol": 1, "role": ROLE,
            "model": "yolov8n-cpu" if ROLE == "vision" else "screen-space-spatial-v2",
            "client": "matrixflow-worker-v2", "status": "ready",
        }))
        print(f"WORKER_READY role={ROLE} protocol=1 auth=github-oidc", flush=True)
        while True:
            raw = await ws.recv()
            await process_message(ws, json.loads(raw), model)
    finally:
        await ws.close()


async def run():
    if ROLE not in {"vision", "spatial"}:
        raise RuntimeError("MF_EI_ROLE must be vision or spatial")
    model = load_model()
    while True:
        try:
            await session(model)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"WORKER_SESSION_LOST role={ROLE} error={type(exc).__name__}: {exc}", flush=True)
            await asyncio.sleep(2)


if __name__ == "__main__":
    asyncio.run(run())
