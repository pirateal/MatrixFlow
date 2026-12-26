# MatrixFlow Distributed Operating Environment — Node Agent v0.1

The coordinator accepts outbound TCP connections from persistent node agents. Agents register machine capabilities and send heartbeats every three seconds. The coordinator maintains live membership and exposes a read-only HTTP JSON status endpoint.

## Build

```sh
cargo build --release
```

## Run locally

Terminal 1:
```sh
./target/release/mf-node coordinator 0.0.0.0:47831 0.0.0.0:47832
```

Terminal 2 (repeat with a different node ID):
```sh
./target/release/mf-node agent 127.0.0.1:47831 cpu-a
```

Inspect membership:
```sh
curl http://127.0.0.1:47832/status
```

The JSON response contains online/total counts and each node's CPU, RAM, OS, architecture, agent version and last heartbeat timestamp. Nodes are marked offline after 10 seconds without a heartbeat. A reconnecting node re-registers and becomes online again.

## Protocol and safety

Newline-delimited JSON over TCP:
- `register`: node identity and machine capabilities.
- `heartbeat`: available RAM and timestamp.
- `ack`: coordinator acknowledgement.

The agent initiates the connection, so workers need no inbound port. No arbitrary command execution is implemented.

**Development prototype only:** control-plane TCP is currently unencrypted and unauthenticated; the HTTP status endpoint is read-only but also unauthenticated. Use only on localhost or a trusted isolated LAN. Do not expose either port to the public internet. TLS, node credentials, task leases and persistent storage are later stages.

RAM reporting currently reads Linux `/proc/meminfo`; unsupported platforms report zero.
