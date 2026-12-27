# MatrixFlow Secure RPC Transport Bridge

## Purpose

Provide a private transport path for experimental `llama.cpp` RPC between independent GitHub Actions CPU runners without exposing the llama.cpp RPC listener to the public Internet.

The first workflow validates the transport only. It does not yet build llama.cpp or claim distributed inference.

## Four-runner topology

- Runner 0 is the rendezvous host and local inference host.
- Runners 1–3 each expose a local TCP service on `127.0.0.1:50052`.
- Each worker initiates an outbound Chisel reverse tunnel over HTTPS/WebSocket.
- The rendezvous host receives the reverse endpoints on loopback ports `51001`, `51002`, and `51003`.
- Later, the coordinator will build llama.cpp with `GGML_RPC=ON` and pass those loopback endpoints to `--rpc`. Runner 0 contributes its own local CPU backend.

## Security design

1. `ggml-rpc-server` must bind only to `127.0.0.1`; never bind it to a public interface.
2. Chisel is pinned to a release and its published checksum is verified before execution.
3. Runner 0 creates a short-lived RSA key pair for bootstrap.
4. The public key and Cloudflare Quick Tunnel URL are published as a run-scoped bootstrap artifact. Workers generate independent random Chisel passwords and encrypt them to the bootstrap public key using RSA-OAEP/SHA-256.
5. Only encrypted credentials are uploaded as artifacts. Runner 0 decrypts them locally and creates a temporary Chisel auth file.
6. Chisel server's SSH host-key fingerprint is published separately. Workers pin that fingerprint when connecting.
7. Chisel reverse listeners bind to `127.0.0.1` on runner 0. The RPC ports are not exposed through Cloudflare.
8. Credentials, private keys, logs, and generated auth files are temporary runner-local data. Artifacts have one-day retention; they contain only the bootstrap public key, URL, encrypted worker credentials, or server fingerprint.

Cloudflare Quick Tunnel provides the public HTTPS ingress only. Chisel provides client authentication, SSH transport encryption, and host-key pinning end-to-end between Chisel peers.

## Validation workflow

Run **MatrixFlow Secure RPC Transport Bridge** manually from GitHub Actions.

The workflow:
- starts one rendezvous endpoint and three worker echo services;
- establishes three authenticated reverse tunnels;
- sends a 2 MiB binary payload through each tunnel;
- verifies exact byte count and SHA-256 on return;
- reports per-path throughput and successful path count.

A successful bridge test proves authenticated encrypted transport and byte integrity. It does not prove llama.cpp RPC compatibility, model sharding, or faster token generation. Those are the next stage after this transport is validated.

## Known limitations

- Chisel and llama.cpp RPC are experimental components; keep this workflow limited to disposable test runners and non-sensitive data.
- Cloudflare Quick Tunnel is a temporary relay, not a high-throughput private network. Its latency and bandwidth may dominate inference.
- The public tunnel URL is not itself a secret. Access control is enforced by Chisel authentication and pinned host identity.
- Four runners provide four separate 4-vCPU / 16-GB environments, not one shared 16-vCPU / 64-GB machine.
