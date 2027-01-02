import hashlib, hmac, os, secrets, sqlite3, time
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT=Path(__file__).parent
DB_PATH=Path(os.environ.get("MEET_DB",str(ROOT/"data"/"meet.sqlite3")))
DB_PATH.parent.mkdir(parents=True,exist_ok=True)
COOKIE="hypercloud_meet_guest"
TTL=43200
MAX_ROOM_PEERS=int(os.getenv("MAX_ROOM_PEERS","8"))
app=FastAPI(title="HyperCloud Meet",version="0.2.0")
app.mount("/assets",StaticFiles(directory=ROOT/"static"),name="assets")

def db():
 c=sqlite3.connect(DB_PATH,timeout=15); c.row_factory=sqlite3.Row
 c.execute("PRAGMA journal_mode=WAL"); c.execute("PRAGMA foreign_keys=ON"); return c
def digest(t): return hashlib.sha256(t.encode()).hexdigest()
def pw_hash(p,s): return hashlib.pbkdf2_hmac("sha256",p.encode(),s,310000)
def init():
 with db() as c:
  c.executescript("""CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY,username TEXT UNIQUE NOT NULL COLLATE NOCASE,display_name TEXT NOT NULL,salt BLOB NOT NULL,password_hash BLOB NOT NULL,created_at INTEGER NOT NULL);
  CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY,user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,expires_at INTEGER NOT NULL);
  CREATE TABLE IF NOT EXISTS rooms(id TEXT PRIMARY KEY,name TEXT NOT NULL,created_by TEXT NOT NULL,created_at INTEGER NOT NULL);""")
  c.execute("INSERT OR IGNORE INTO rooms VALUES('lobby','Main lobby','system',?)",(int(time.time()),))
@app.on_event("startup")
async def startup(): init()
def user_token(token):
 if not token:return None
 with db() as c:r=c.execute("SELECT u.id,u.username,u.display_name FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?",(digest(token),int(time.time()))).fetchone()
 return dict(r) if r else None
def auth(req):
 u=user_token(req.cookies.get(COOKIE))
 if not u:raise HTTPException(401,"Guest session expired; reload to rejoin")
 return u
class Room(BaseModel): name:str=Field(min_length=2,max_length=48)
def set_session(resp,uid):
 token=secrets.token_urlsafe(32)
 with db() as c:c.execute("INSERT INTO sessions VALUES(?,?,?)",(digest(token),uid,int(time.time())+TTL))
 resp.set_cookie(COOKIE,token,httponly=True,secure=os.getenv("COOKIE_SECURE","false").lower()=="true",samesite="lax",max_age=TTL,path="/")
@app.get("/")
async def home():return FileResponse(ROOT/"static"/"index.html")
@app.get("/api/health")
async def health():return {"ok":True,"service":"hypercloud-meet","version":app.version,"access":"open-guest"}
@app.post("/api/guest")
async def guest(req:Request,resp:Response):
 existing=user_token(req.cookies.get(COOKIE))
 if existing:return {"user":existing}
 uid=secrets.token_urlsafe(12); username="guest-"+secrets.token_hex(8); name="Guest "+secrets.token_hex(2).upper()
 salt=secrets.token_bytes(16); random_secret=secrets.token_urlsafe(48)
 with db() as c:
  c.execute("INSERT INTO users VALUES(?,?,?,?,?,?)",(uid,username,name,salt,pw_hash(random_secret,salt),int(time.time())))
 set_session(resp,uid)
 return {"user":{"id":uid,"username":username,"display_name":name}}
@app.get("/api/ice")
async def ice(req:Request):
 auth(req)
 urls=[x.strip() for x in os.getenv("TURN_URLS","").split(",") if x.strip()]
 servers=[{"urls":"stun:stun.l.google.com:19302"}]
 secret=os.getenv("TURN_SHARED_SECRET","")
 if urls and secret:
  expiry=int(time.time())+43200; username=str(expiry)+":"+secrets.token_urlsafe(8)
  credential=__import__("base64").b64encode(__import__("hmac").new(secret.encode(),username.encode(),hashlib.sha1).digest()).decode()
  servers.append({"urls":urls,"username":username,"credential":credential})
 return {"iceServers":servers}
@app.get("/api/me")
async def me(req:Request):return {"user":auth(req)}
@app.get("/api/rooms")
async def rooms(req:Request):
 auth(req)
 with db() as c:rs=c.execute("SELECT id,name,created_at FROM rooms ORDER BY created_at").fetchall()
 return {"rooms":[dict(x) for x in rs]}
@app.post("/api/rooms")
async def create_room(b:Room,req:Request):
 u=auth(req);rid=secrets.token_urlsafe(8)
 with db() as c:c.execute("INSERT INTO rooms VALUES(?,?,?,?)",(rid,b.name.strip(),u["id"],int(time.time())))
 return {"room":{"id":rid,"name":b.name.strip()}}
class Hub:
 def __init__(self):self.rooms={};self.names={}
 async def send(self,room,msg,exclude=None):
  dead=[]
  for uid,ws in list(self.rooms.get(room,{}).items()):
   if uid==exclude:continue
   try:await ws.send_json(msg)
   except Exception:dead.append(uid)
  for uid in dead:self.rooms.get(room,{}).pop(uid,None)
 async def leave(self,room,uid):
  p=self.rooms.get(room,{ });p.pop(uid,None);self.names.pop(uid,None)
  if p:await self.send(room,{"type":"presence","users":[{"id":x,"name":self.names.get(x,"Guest")} for x in p]})
  else:self.rooms.pop(room,None)
hub=Hub()
@app.websocket("/ws/{room_id}")
async def socket(ws:WebSocket,room_id:str):
 origin=ws.headers.get("origin","")
 host=ws.headers.get("host","")
 if origin and __import__("urllib.parse",fromlist=["urlparse"]).urlparse(origin).netloc!=host:
  await ws.close(code=4403);return
 u=user_token(ws.cookies.get(COOKIE))
 if not u:await ws.close(code=4401);return
 with db() as c:r=c.execute("SELECT id FROM rooms WHERE id=?",(room_id,)).fetchone()
 if not r:await ws.close(code=4404);return
 peers=hub.rooms.setdefault(room_id,{})
 if len(peers)>=MAX_ROOM_PEERS and u["id"] not in peers:await ws.close(code=4429);return
 await ws.accept();peers[u["id"]]=ws;hub.names[u["id"]]=u["display_name"]
 await hub.send(room_id,{"type":"presence","users":[{"id":x,"name":hub.names.get(x,"Guest")} for x in peers]})
 try:
  while True:
   m=await ws.receive_json()
   if m.get("type")=="signal":
    target=str(m.get("to",""))
    if target in hub.rooms.get(room_id,{}):await hub.rooms[room_id][target].send_json({"type":"signal","from":u["id"],"payload":m.get("payload",{})})
   elif m.get("type")=="chat":
    msg=str(m.get("text","")).strip()[:1000]
    if msg:await hub.send(room_id,{"type":"chat","user":u["display_name"],"user_id":u["id"],"text":msg,"at":int(time.time())})
 except (WebSocketDisconnect,Exception):pass
 finally:await hub.leave(room_id,u["id"])
