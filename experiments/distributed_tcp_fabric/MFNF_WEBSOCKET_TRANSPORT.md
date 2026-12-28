# MFNF WebSocket transport milestone

## Purpose

The durable MFNF task protocol currently runs over a verified direct TLS socket
in loopback CI, while the three-job hosted-runner test proves independent
execution using GitHub Actions artifacts. This milestone adds a bounded
WebSocket byte-stream adapter so the same length-prefixed MFNF records can be
carried over a secure WebSocket endpoint.

This is intended for an outbound worker connection through an HTTPS tunnel:
hosted workers do not need inbound listeners, and a coordinator can publish a
short-lived WSS endpoint through a tunnel provider.

## Implemented in this milestone

- `mfnf_websocket_transport.py` implements a minimal RFC 6455 binary-message
  adapter with socket-like `sendall` and `recv` methods.
- The client uses `wss://`, the system CA store, and hostname verification.
- The server accepts the WebSocket upgrade on an already accepted local
  connection. A tunnel connector can forward the public WSS endpoint to this
  local HTTP/WebSocket listener.
- Binary message boundaries are translated into the byte-stream interface
  expected by the existing MFNF record framing.
- Frame sizes are bounded at 8 MiB. The v1 adapter deliberately rejects
  fragmented data messages and accepts binary application messages only.
- `test_mfnf_websocket_transport.py` verifies a TLS-protected loopback
  WebSocket round trip with a payload larger than 32 KiB.

## Security boundary

A WSS tunnel typically terminates public TLS at the tunnel edge and carries
traffic through the provider's encrypted tunnel to the local connector. This
is not the same as the existing direct worker-to-coordinator TLS session.
The worker registration HMAC remains required at the MFNF application layer.
Do not publish the one-time worker secret in a public issue, log, or repository
file. Pass connection details only through a private workflow artifact or
another access-controlled channel, and retain the lease token only on the
coordinator.

The current adapter is a transport primitive, not yet a complete hosted-runner
deployment. The next step is to add a short-lived tunnel-backed coordinator job,
publish its WSS endpoint and one-time worker secret through a private Actions
artifact, and have a separate worker job connect outbound, execute one tile,
and return the result over the same live connection.

## Current scope

The existing artifact-based three-job workflow remains the verified
cross-runner baseline. The WebSocket test is currently a same-runner transport
regression test; it does not yet prove a live WSS connection between separate
GitHub-hosted runners. Do not describe it as a cross-runner network result
until that hosted-runner test passes.
