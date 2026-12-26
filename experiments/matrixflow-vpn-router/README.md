# MatrixFlow VPN Router — single-node prototype

A single Linux gateway for securely routing a client's internet traffic through a remote machine.

## Architecture

- WireGuard is the preferred transport when the gateway has a reachable UDP port and a stable address.
- Tailscale is the first implementation target because it can establish authenticated connectivity through NAT and relay when direct paths are unavailable.
- The Linux node is advertised as an **exit node**; the client explicitly selects it. No public unauthenticated proxy is created.
- The gateway must be a persistent VM or a self-hosted Linux runner under the operator's control.

## Important hosting constraint

A standard GitHub-hosted Actions runner is an ephemeral CI worker, not a supported always-on VPN host. Its address is not guaranteed to be stable, inbound networking is restricted, and the VM is destroyed after the job. Use GitHub Actions to test this repository, not as a permanent public VPN service. The existing MatrixFlow Linux desktop runner can be used for a short connectivity experiment only if its owner confirms it is a persistent, authorized host.

## Security model

- Never commit Tailscale auth keys, WireGuard private keys, client configs, or recovery codes.
- Supply `TS_AUTHKEY` through the host's secret manager/environment.
- Use a dedicated tailnet/device tag and an ACL that grants access only to the intended client.
- Do not enable SSH or an HTTP/SOCKS proxy as a substitute for the VPN.
- Advertise an exit node only on a machine you administer and are authorized to use.
- Verify the client's public egress address and DNS behavior before routing all traffic.

## First deployment (Ubuntu/Debian)

1. Use a persistent Linux VM with outbound internet and permission to enable IP forwarding.
2. Install Tailscale and authenticate the node with a short-lived, pre-authorized auth key.
3. Run `sudo ./scripts/enable-exit-node.sh`.
4. Approve the exit-node advertisement in the Tailscale admin console if required.
5. On the client, connect to the tailnet and select this node as the exit node.
6. Test DNS, IPv4, IPv6, and fail-closed behavior before normal use.

## Scripts

- `scripts/preflight.sh`: read-only environment and capability checks.
- `scripts/enable-exit-node.sh`: enables forwarding and advertises this host as a Tailscale exit node. It does not install Tailscale or expose a public listener.

## Validation

Run:

```bash
bash scripts/preflight.sh
bash -n scripts/preflight.sh scripts/enable-exit-node.sh
```

The CI workflow performs shell syntax and safety checks only. It does not create a VPN or deploy a runner.

## Roadmap

1. Confirm whether the currently launched Linux environment is persistent and authorized for gateway use.
2. Run preflight and inspect TUN, forwarding, firewall, and outbound connectivity.
3. Bring up one authenticated exit node and connect one test client.
4. Verify egress IP, DNS leak resistance, IPv6 behavior, throughput, latency, and disconnect behavior.
5. Only then consider a router mode or multiple clients.
