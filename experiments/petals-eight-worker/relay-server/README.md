# MatrixFlow high-capacity libp2p relay

This is a standalone Circuit Relay v2 node for MatrixFlow experiments. It does not host model weights or run inference; it forwards encrypted libp2p traffic between the coordinator and the four Petals workers.

## Why we need it

The pinned Hivemind p2pd release uses go-libp2p v0.32.1. In that version, Circuit Relay v2 defaults to a 128 KiB data limit in each direction per relayed connection, with a two-minute duration. The relay implementation enforces the byte limit on the whole relayed connection, not on an individual application message. See the [v0.32.1 relay defaults](https://github.com/libp2p/go-libp2p/blob/v0.32.1/p2p/protocol/circuitv2/relay/resources.go) and [relay forwarding implementation](https://github.com/libp2p/go-libp2p/blob/v0.32.1/p2p/protocol/circuitv2/relay/relay.go).

MatrixFlow's Hermes experiment sent a 262,722-byte first KV-prefill request. The receiving worker logged only 98,295 bytes before its stream was reset. That is consistent with a 128 KiB per-direction circuit budget after accounting for earlier traffic on the same circuit. The configuration of every public relay used in the experiment is not known, so this is a strong working diagnosis rather than proof that every relay has the default.

This node raises the default limit to 256 MiB per direction per circuit and the default circuit lifetime to 45 minutes. Smaller prefill chunks can help with per-message limits, but do not bypass a cumulative per-circuit byte limit when the same relay circuit is reused by an inference session.

## Build and run

Requirements: Go 1.21 or newer.

Linux:
    go build -o matrixflow-relay .
    ./matrixflow-relay -public-ip YOUR_PUBLIC_IPV4 -force-public -allow-peers PEER_ID_1,PEER_ID_2

Windows deployment (recommended first host):
1. Download the [Windows deployment bundle from relay CI run #51935279903](https://github.com/pirateal/MatrixFlow/actions/runs/51935279903/artifacts/17906104356). It already contains `matrixflow-relay.exe`, the launcher, firewall scripts, and this README.
2. Copy `start-relay-windows.bat`, `install-relay-firewall.bat`, and `remove-relay-firewall.bat` alongside the executable (or clone this repository branch).
3. Right-click `install-relay-firewall.bat` and run as Administrator. It opens inbound TCP 4001 and UDP 4001 in Windows Defender Firewall. Use `remove-relay-firewall.bat` as Administrator to undo those rules.
4. Forward both TCP 4001 and UDP 4001 on the router to this PC. Reserve a fixed LAN address for the PC in the router so the forwarding target does not change.
5. Set the peer allow-list to the coordinator and worker peer IDs. The launcher prompts for this if `MATRIXFLOW_RELAY_ALLOW_PEERS` is unset.
6. Run `start-relay-windows.bat`. It prompts for the externally reachable public IPv4 address and starts the relay. Keep the console open while workers are connected. For a public relay, the launch must also pass -force-public after port forwarding is verified.

The process creates matrixflow-relay-key.bin on first launch and reuses it on subsequent launches. Keep this key file private and backed up; deleting it changes the relay's peer ID.

The relay uses 0.0.0.0 listen addresses and, when -public-ip is supplied, advertises the public TCP and QUIC addresses. -force-public is opt-in and should be enabled only after the router forwards the ports correctly. If the ISP uses carrier-grade NAT (CGNAT), inbound hosting from the home connection will not work without a public address or a separate VPS. A router's WAN/Internet IPv4 address that differs from the public address reported by an external IP-check service, or falls in `100.64.0.0/10`, is a strong indication of upstream NAT. In that case do not advertise the home address; use a VPS with a public IPv4 address instead.

## MatrixFlow client configuration

The server prints lines such as:

    MATRIXFLOW_RELAY_PEER_ID=12D3...
    MATRIXFLOW_RELAY_ADVERTISE=/ip4/PUBLIC_IP/tcp/4001/p2p/12D3...
    MATRIXFLOW_RELAY_ADVERTISE=/ip4/PUBLIC_IP/udp/4001/quic-v1/p2p/12D3...

Add one or both advertised addresses to MFC_STATIC_RELAY_ADDRESSES in both the staged controller and worker workflow environments. Keep the /p2p/PEER_ID suffix; do not add /p2p-circuit to the relay's own address.

## Access control and operational caution

A peer allow-list is required. Supply -allow-peers ID1,ID2,... or MATRIXFLOW_RELAY_ALLOW_PEERS with the exact peer IDs allowed to reserve/use the relay. Both the coordinator and every worker that can be a source or destination must be listed.

The explicit value -allow-peers "*" disables peer filtering and permits any peer to reserve/use the relay. Use this only for a short, controlled connectivity test; it turns the node into a public bandwidth relay. The safe default is to refuse startup when no allow-list is configured. Both ends of each relayed connection must be in the list. The relay also caps concurrent circuits per peer; tune -max-circuits, -max-data-mib, and -max-duration to the available bandwidth and risk.

The 256 MiB setting is per circuit and per direction, not a global bandwidth quota. It is intentionally bounded, but a public relay can still consume significant upload bandwidth. Monitor the machine and router traffic while testing.


## Automated integration test

The relay CI runs a live in-process test with two client peers and one relay. It checks the advertised reservation limit, sends a 5,505,024-byte payload (256 KiB + 1 MiB + 4 MiB) over one relay circuit, echoes it back, and compares the SHA-256 digest. This proves the configured relay accepts and forwards more than 128 KiB on a single circuit in the pinned Go library version; it does not yet prove connectivity from an external GitHub runner to a deployed relay.
