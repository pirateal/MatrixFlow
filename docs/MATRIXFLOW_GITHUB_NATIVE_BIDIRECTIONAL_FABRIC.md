# MatrixFlow GitHub-Native Bidirectional Fabric

Status: implementation committed; live GitHub Actions run required for validation.

## Design

Two independent GitHub-hosted Ubuntu runners exchange binary payloads using only GitHub Actions Artifacts and the GitHub Actions REST API. No Cloudflare account, public listener, third-party relay, or long-lived secret is required.

Each runner:
1. Generates a deterministic role-specific binary payload.
2. Publishes it as a run-scoped artifact.
3. Polls the current workflow run's artifact listing until the peer payload appears.
4. Downloads and verifies the peer payload using SHA-256.
5. Computes a deterministic reverse-and-XOR transform over the received bytes.
6. Publishes its response artifact and waits for the peer's response.
7. Downloads and verifies the response identity, length and checksum.

The two jobs execute independently and overlap. This is simultaneous bidirectional application-level exchange, but it is **artifact-mediated store-and-forward**, not a live socket, streaming transport, direct runner-to-runner TCP, or RDMA.

## Run

Open Actions → **MatrixFlow GitHub-Native Bidirectional Runner Exchange** → Run workflow. Select a payload size from 1 to 64 MiB per runner (default 4 MiB).

The workflow needs only the automatically provided `GITHUB_TOKEN` with `actions: read`; artifact upload/download is handled by the official Actions artifact actions.

## Measurements and limitations

The initial milestone proves independent-runner rendezvous, two-way binary exchange, deterministic compute on received data, and exact integrity. It does not yet measure transport goodput accurately or demonstrate a performance advantage. Artifact service latency includes upload finalization, API polling, download and orchestration.

Next, record timestamps for publish start/end, artifact discovery, download completion, transform time and end-to-end round trip. Compare with the existing live TCP/relay fabric using the same payload sizes and repeat counts. Keep artifact transport as a robust control-plane/bulk-handoff path even if a live stream is later added.
