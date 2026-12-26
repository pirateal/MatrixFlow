# MatrixFlow Distributed Operating Environment — Node Agent v0.1

Stage 1 establishes the control-plane connection: a coordinator accepts outbound TCP connections from persistent node agents. Agents register their machine capabilities and send periodic heartbeats. The coordinator prints a live membership event stream.

## Build

```sh
cargo build --release
```

## Run locally

Terminal 1:
```sh
./target/release/mf-node coordinator 0.0.0.0:47831
```

Terminal 2 (repeat with a different node ID for additional processes):
```sh
./target/release/mf-node agent 127.0.0.1:47831 cpu-a
```

Expected coordinator events include `NODE_REGISTERED` and `NODE_HEARTBEAT`.

## Protocol

Newline-delimited JSON messages:
- `register`: node ID, hostname, OS, architecture, logical CPU count, total RAM and agent version.
- `heartbeat`: node ID, available RAM and Unix timestamp.
- `ack`: coordinator acknowledgement.

The agent initiates the connection, so a node does not need an inbound port opened. The coordinator handles each connection in its own thread.

## Safety and current limitations

- **Development prototype only.** This v0.1 transport is plain TCP without authentication or encryption. Use only on localhost or a trusted isolated LAN. Do not expose it to the public internet.
- No arbitrary command execution is implemented. This agent only reports metadata and heartbeats.
- The coordinator currently logs membership events; persistent membership, expiry, task leases and memory objects come in later stages.
- RAM reporting currently uses Linux `/proc/meminfo`; unsupported platforms report zero rather than inventing values.
- Multiple agents on one host are useful protocol tests, not evidence of multiple physical machines.
