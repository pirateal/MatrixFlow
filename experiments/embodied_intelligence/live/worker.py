import asyncio, json, os, sys, time, base64, io
import websockets

ROLE = os.environ.get("MF_EI_ROLE", "vision")
URL = os.environ["MF_EI_RELAY"]
TOKEN = os.environ["MF_EI_TOKEN"]

async def run():
    async with websockets.connect(URL, max_size=20*1024*1024, ping_interval=20) as ws:
        await ws.send(json.dumps({"role":ROLE,"token":TOKEN}))
        print(await ws.recv(), flush=True)
        if ROLE == "vision":
            from ultralytics import YOLO
            model = YOLO("yolov8n.pt")
            print("VISION_MODEL_READY=yolov8n", flush=True)
        while True:
            msg = json.loads(await ws.recv())
            if ROLE == "vision" and msg.get("type") == "frame":
                import numpy as np
                from PIL import Image
                raw = base64.b64decode(msg["image"])
                image = Image.open(io.BytesIO(raw)).convert("RGB")
                result = model.predict(image, imgsz=640, conf=0.25, verbose=False)[0]
                names = result.names
                detections = []
                if result.boxes is not None:
                    for box in result.boxes:
                        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                        detections.append({
                            "label": names[int(box.cls[0])],
                            "confidence": round(float(box.conf[0]), 3),
                            "xyxy": xyxy
                        })
                await ws.send(json.dumps({"type":"detections","payload":{
                    "frame_id":msg.get("frame_id"),"width":image.width,"height":image.height,
                    "detections":detections
                }}))
            elif ROLE == "spatial" and msg.get("type") == "detections":
                p = msg.get("payload", {})
                w, h = max(1,p.get("width",1)), max(1,p.get("height",1))
                objects = []
                for i,d in enumerate(p.get("detections",[])):
                    x1,y1,x2,y2 = d["xyxy"]
                    cx,cy=(x1+x2)/2,(y1+y2)/2
                    objects.append({
                        "object_id":f"obj_{i:03d}","class":d["label"],
                        "confidence":d["confidence"],"screen_center":[round(cx,1),round(cy,1)],
                        "normalized_center":[round(cx/w,4),round(cy/h,4)],
                        "relative_region":("left" if cx<w/3 else "right" if cx>2*w/3 else "center")
                            + "_" + ("upper" if cy<h/3 else "lower" if cy>2*h/3 else "middle"),
                        "bbox":d["xyxy"]
                    })
                scene = {
                    "frame_id":p.get("frame_id"),"screen_size":[w,h],
                    "object_count":len(objects),"objects":objects,
                    "summary":"Detected " + str(len(objects)) + " visible COCO objects."
                }
                await ws.send(json.dumps({"type":"scene_result","payload":scene}))
asyncio.run(run())
