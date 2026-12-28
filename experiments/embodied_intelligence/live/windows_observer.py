import argparse, asyncio, base64, json, io, time
import mss
from PIL import Image
import websockets

async def main():
    ap=argparse.ArgumentParser(description="MatrixFlow Windows game observer (read-only)")
    ap.add_argument("--url",required=True,help="wss:// temporary runner tunnel URL")
    ap.add_argument("--token",required=True,help="one-run token from workflow summary")
    ap.add_argument("--monitor",type=int,default=1)
    ap.add_argument("--interval",type=float,default=3.0)
    args=ap.parse_args()
    async with mss.mss() as sct:
        mon=sct.monitors[args.monitor]
        async with websockets.connect(args.url, max_size=20*1024*1024, ping_interval=20) as ws:
            await ws.send(json.dumps({"role":"agent","token":args.token}))
            print("Connected:",await ws.recv())
            frame=0
            while True:
                shot=sct.grab(mon)
                img=Image.frombytes("RGB",shot.size,shot.rgb)
                img.thumbnail((1280,720))
                buf=io.BytesIO()
                img.save(buf,format="JPEG",quality=75)
                frame+=1
                await ws.send(json.dumps({"to":"vision","type":"frame","frame_id":frame,
                    "image":base64.b64encode(buf.getvalue()).decode("ascii")}))
                try:
                    response=json.loads(await asyncio.wait_for(ws.recv(),timeout=20))
                    print(json.dumps(response.get("payload",response),indent=2))
                except asyncio.TimeoutError:
                    print("No scene response within 20 seconds.")
                await asyncio.sleep(args.interval)

if __name__=="__main__":
    asyncio.run(main())
