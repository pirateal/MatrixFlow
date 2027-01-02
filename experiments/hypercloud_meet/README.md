# HyperCloud Meet — Open Guest Mode

A mobile-first public meeting lobby and browser WebRTC video rooms. Visitors open the website and are admitted as temporary guests automatically: no accounts, passwords, email addresses or registration.

## Guest experience
- Opening the website creates a random guest identity and immediately enters the Main lobby.
- Share the website URL; anyone with it can enter the same open lobby.
- Camera and microphone remain off until each visitor enables them.
- Participants can create/join rooms, chat, and use browser peer-to-peer WebRTC.
- Guest sessions expire after 12 hours. The app generates names automatically.

## Local run
```bash
cd experiments/hypercloud_meet
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
COOKIE_SECURE=false uvicorn app:app --host 0.0.0.0 --port 8080
```
Open http://localhost:8080. Camera/microphone access requires HTTPS on phones.

## Networking and limits
The initial build uses public STUN only. Some mobile carrier/NAT combinations require TURN; configure TURN_URLS and TURN_SHARED_SECRET for short-lived relay credentials. Rooms are capped at eight peers and use a peer-to-peer mesh, so bandwidth/CPU grows with each participant. Larger rooms need an SFU.

## Public-access warning
This is an open public lobby: anyone who knows the URL can join, see participant presence, send room chat, and attempt to join calls. Do not discuss confidential matters. There is no account-based identity, invite restriction, moderation, recording, or abuse reporting yet. Add rate limits, moderation, room controls and TURN before treating it as a public production service.

## HyperCloud deployment
A persistent Ubuntu x86-64 or ARM64 host with Docker Compose and durable storage is required for a stable service. The current GitHub Actions Quick Tunnel is temporary; its address and in-memory presence disappear when the runner ends, and its demo database is ephemeral. Use TLS, WebSocket upgrade support, a durable /data volume and backups for a persistent deployment.

Health: GET /api/health.
