import asyncio
import base64
import io
import json
import os
import random
import time

import websockets

ROLE = os.environ.get("MF_EI_ROLE", "vision")
URL = os.environ["MF_EI_RELAY"]
MAX_CONNECT_ATTEMPTS = int(os.environ.get("MF_EI_CONNECT_ATTEMPTS", "120"))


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
            ws = await websockets.connect(
                URL, max_size=20 * 1024 * 1024, ping_interval=20,
                open_timeout=15, close_timeout=5
            )
            return ws
        except (OSError, asyncio.TimeoutError, websockets.WebSocketException) as exc:
            delay = min(15.0, 2.0 + attempt * 0.25) + random.uniform(0, 1)
            print(f"CONNECT_RETRY role={ROLE} error={type(exc).__name__}: {exc}; retry_in={delay:.1f}s", flush=True)
            await asyncio.sleep(delay)
    raise RuntimeError(f"{ROLE} could not connect after {MAX_CONNECT_ATTEMPTS} attempts")


async def run():
    model = load_model()
    ws = await connect_with_retry()
    try:
        await ws.send(json.dumps({"role": ROLE}))
        registered = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
        if registered.get("type") != "registered" or registered.get("role") != ROLE:
            raise RuntimeError(f"Unexpected relay registration response: {registered}")
        await ws.send(json.dumps({
            "type": "ready", "role": ROLE,
            "model": "yolov8n" if ROLE == "vision" else "screen-space-spatial-v1",
            "status": "ready"
        }))
        print(f"WORKER_READY role={ROLE}", flush=True)
        print(f"CONDUCTOR: {ROLE} module is booted and ready.", flush=True)

        while True:
            msg = json.loads(await ws.recv())

            if ROLE == "vision" and msg.get("type") == "frame":
                from PIL import Image
                raw = base64.b64decode(msg["image"])
                image = Image.open(io.BytesIO(raw)).convert("RGB")
                result = model.predict(image, imgsz=640, conf=0.25, verbose=False)[0]
                detections = []
                if result.boxes is not None:
                    for box in result.boxes:
                        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                        detections.append({
                            "label": result.names[int(box.cls[0])],
                            "confidence": round(float(box.conf[0]), 3),
                            "xyxy": xyxy
                        })
                await ws.send(json.dumps({
                    "type": "detections",
                    "payload": {
                        "frame_id": msg.get("frame_id"),
                        "width": image.width, "height": image.height,
                        "detections": detections
                    }
                }))

            elif ROLE == "spatial" and msg.get("type") == "detections":
                p = msg.get("payload", {})
                w, h = max(1, p.get("width", 1)), max(1, p.get("height", 1))
                objects = []
                for i, detection in enumerate(p.get("detections", [])):
                    x1, y1, x2, y2 = detection["xyxy"]
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    horizontal = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "center"
                    vertical = "upper" if cy < h / 3 else "lower" if cy > 2 * h / 3 else "middle"
                    objects.append({
                        "object_id": f"obj_{i:03d}", "class": detection["label"],
                        "confidence": detection["confidence"],
                        "screen_center": [round(cx, 1), round(cy, 1)],
                        "normalized_center": [round(cx / w, 4), round(cy / h, 4)],
                        "relative_region": horizontal + "_" + vertical,
                        "bbox": detection["xyxy"]
                    })
                scene = {
                    "frame_id": p.get("frame_id"), "screen_size": [w, h],
                    "object_count": len(objects), "objects": objects,
                    "summary": f"Detected {len(objects)} visible COCO objects."
                }
                await ws.send(json.dumps({"type": "scene_result", "payload": scene}))

    finally:
        await ws.close()


if __name__ == "__main__":
    asyncio.run(run())
