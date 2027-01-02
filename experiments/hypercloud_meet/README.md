# HyperCloud Meet

Mobile-first multi-user meeting lobby and WebRTC video rooms for MatrixFlow HyperCloud.

## Implemented
- Account registration/login; PBKDF2-SHA256 password hashing and opaque server-side sessions.
- SQLite persistence (WAL) for users, sessions and rooms.
- Lobby, room creation, online presence, room chat and WebSocket signalling.
- Browser peer-to-peer WebRTC audio/video, mute and camera controls.
- Responsive phone/desktop interface and Docker Compose deployment.

## Local run
```bash
cd experiments/hypercloud_meet
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
COOKIE_SECURE=false uvicorn app:app --host 0.0.0.0 --port 8080
```
Open http://localhost:8080. Phone camera/microphone access requires HTTPS.

## HyperCloud deployment
Deploy on a persistent Ubuntu x86-64 or ARM64 host with Docker Compose and durable disk:
```bash
docker compose up -d --build
```
Put a TLS reverse proxy in front of port 8080, preserve WebSocket upgrade headers, set COOKIE_SECURE=true, and retain the /data volume. Back up the SQLite database.

## Video networking
The initial browser mesh uses public STUN only. This is a development baseline, not reliable for every mobile carrier/NAT. Production requires a TURN relay (e.g. coturn) with short-lived credentials injected into ICE configuration. Mesh bandwidth/CPU grows with participants; rooms are capped at eight. Use an SFU for larger rooms.

## Production hardening still required
Add rate limiting, invite/email verification, password reset, abuse protections, room ownership/access control, moderation, TURN credentials and rotation, monitoring, and tested backups. Consider PostgreSQL before multi-instance deployment. Chat/signalling use authenticated TLS/WebSockets; WebRTC media uses DTLS-SRTP. No recording or verified end-to-end identity is implemented.

Health: GET /api/health.
