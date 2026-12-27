/**
 * MatrixFlow bidirectional relay.
 * Clients connect outbound over WSS; the Durable Object routes binary frames.
 * Binary frame format: UTF-8 JSON header, newline, raw payload bytes.
 */
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health") {
      return Response.json({ service: "matrixflow-cloudflare-relay", status: "ok" });
    }
    if (url.pathname === "/connect") {
      const id = env.RELAY.idFromName("matrixflow-default-room");
      return env.RELAY.get(id).fetch(request);
    }
    return new Response("Not found", { status: 404 });
  }
};

export class MatrixFlowRelay {
  constructor(state, env) {
    this.state = state;
    this.env = env;
  }

  async fetch(request) {
    const url = new URL(request.url);
    if (url.pathname !== "/connect") return new Response("Not found", { status: 404 });
    if (request.headers.get("Upgrade")?.toLowerCase() !== "websocket") {
      return new Response("WebSocket upgrade required", { status: 426 });
    }
    const supplied = request.headers.get("Authorization") || "";
    if (!this.env.RELAY_TOKEN || supplied !== `Bearer ${this.env.RELAY_TOKEN}`) {
      return new Response("Unauthorized", { status: 401 });
    }
    const peer = url.searchParams.get("peer");
    if (!peer || !/^[A-Za-z0-9._-]{1,64}$/.test(peer)) {
      return new Response("Invalid peer identifier", { status: 400 });
    }

    const pair = new WebSocketPair();
    const client = pair[0];
    const server = pair[1];
    const existing = this.state.getWebSockets();
    this.state.acceptWebSocket(server, [peer]);
    server.serializeAttachment({ peer, connectedAt: Date.now() });
    server.send(JSON.stringify({ type: "ready", peer }));
    // Inform the new peer about existing peers and notify existing peers.
    for (const socket of existing) {
      const existingPeer = socket.deserializeAttachment()?.peer;
      if (existingPeer && existingPeer !== peer) {
        try { server.send(JSON.stringify({ type: "peer_joined", peer: existingPeer })); } catch (_) {}
        try { socket.send(JSON.stringify({ type: "peer_joined", peer })); } catch (_) {}
      }
    }
    return new Response(null, { status: 101, webSocket: client });
  }

  webSocketMessage(socket, message) {
    if (typeof message === "string") {
      // Control messages are deliberately not routed to arbitrary peers.
      try { socket.send(JSON.stringify({ type: "error", error: "text_frames_not_supported" })); } catch (_) {}
      return;
    }
    const bytes = new Uint8Array(message);
    let split = -1;
    for (let i = 0; i < bytes.length; i++) {
      if (bytes[i] === 10) { split = i; break; }
    }
    if (split < 1) {
      socket.send(JSON.stringify({ type: "error", error: "invalid_frame" }));
      return;
    }
    let header;
    try {
      header = JSON.parse(new TextDecoder().decode(bytes.slice(0, split)));
    } catch (_) {
      socket.send(JSON.stringify({ type: "error", error: "invalid_header" }));
      return;
    }
    const source = socket.deserializeAttachment()?.peer;
    if (!source || header.from !== source || typeof header.to !== "string" ||
        !/^[A-Za-z0-9._-]{1,64}$/.test(header.to)) {
      socket.send(JSON.stringify({ type: "error", error: "invalid_route" }));
      return;
    }
    const targets = this.state.getWebSockets(header.to);
    if (!targets.length) {
      socket.send(JSON.stringify({ type: "error", error: "peer_not_connected", to: header.to }));
      return;
    }
    for (const target of targets) {
      try { target.send(message); } catch (_) {}
    }
  }

  webSocketClose(socket, code, reason) {
    const peer = socket.deserializeAttachment()?.peer;
    try { socket.close(code, reason); } catch (_) {}
    if (peer) {
      for (const other of this.state.getWebSockets()) {
        try { other.send(JSON.stringify({ type: "peer_left", peer })); } catch (_) {}
      }
    }
  }

  webSocketError(socket) {
    try { socket.close(1011, "relay socket error"); } catch (_) {}
  }
}
