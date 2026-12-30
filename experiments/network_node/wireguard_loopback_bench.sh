#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-.}"
mkdir -p "$OUT_DIR"
TMP="$(mktemp -d)"
NS_A="mf-wg-a"
NS_B="mf-wg-b"
cleanup() {
  ip netns exec "$NS_B" pkill iperf3 2>/dev/null || true
  ip netns del "$NS_A" 2>/dev/null || true
  ip netns del "$NS_B" 2>/dev/null || true
  rm -rf "$TMP"
}
trap cleanup EXIT

if ! modprobe wireguard 2>/dev/null; then
  echo "WIREGUARD_MODPROBE_UNAVAILABLE"
fi
if ! ip link add mf-wg-probe type wireguard 2>/dev/null; then
  echo "WIREGUARD_KERNEL_UNAVAILABLE"
  exit 0
fi
ip link del mf-wg-probe

ip netns add "$NS_A"
ip netns add "$NS_B"
ip link add mf-veth-a type veth peer name mf-veth-b
ip link set mf-veth-a netns "$NS_A"
ip link set mf-veth-b netns "$NS_B"
ip -n "$NS_A" link set lo up
ip -n "$NS_B" link set lo up
ip -n "$NS_A" addr add 192.0.2.1/30 dev mf-veth-a
ip -n "$NS_B" addr add 192.0.2.2/30 dev mf-veth-b
ip -n "$NS_A" link set mf-veth-a up
ip -n "$NS_B" link set mf-veth-b up

wg genkey > "$TMP/a.key"
wg genkey > "$TMP/b.key"
A_PUB="$(wg pubkey < "$TMP/a.key")"
B_PUB="$(wg pubkey < "$TMP/b.key")"
ip -n "$NS_A" link add wg0 type wireguard
ip -n "$NS_B" link add wg0 type wireguard
ip netns exec "$NS_A" wg set wg0 private-key "$TMP/a.key" listen-port 51820 \
  peer "$B_PUB" endpoint 192.0.2.2:51821 allowed-ips 10.239.0.2/32 persistent-keepalive 1
ip netns exec "$NS_B" wg set wg0 private-key "$TMP/b.key" listen-port 51821 \
  peer "$A_PUB" endpoint 192.0.2.1:51820 allowed-ips 10.239.0.1/32 persistent-keepalive 1
ip -n "$NS_A" addr add 10.239.0.1/30 dev wg0
ip -n "$NS_B" addr add 10.239.0.2/30 dev wg0
ip -n "$NS_A" link set wg0 mtu 1420 up
ip -n "$NS_B" link set wg0 mtu 1420 up

ip netns exec "$NS_A" ping -c 3 -W 2 10.239.0.2
ip netns exec "$NS_B" iperf3 -s -D -p 5201
sleep 1
ip netns exec "$NS_A" iperf3 -c 10.239.0.2 -p 5201 -t 3 -P 4 -J > "$OUT_DIR/wireguard-ab.json"
ip netns exec "$NS_A" iperf3 -c 10.239.0.2 -p 5201 -t 3 -P 4 -R -J > "$OUT_DIR/wireguard-ba.json"

python3 - "$OUT_DIR/wireguard-ab.json" "$OUT_DIR/wireguard-ba.json" <<'PY'
import json,sys
for label,path in zip(("A_TO_B","B_TO_A"),sys.argv[1:]):
    data=json.load(open(path))
    sent=data.get("end",{}).get("sum_sent",{}).get("bits_per_second",0)
    received=data.get("end",{}).get("sum_received",{}).get("bits_per_second",0)
    measured=max(sent,received)/1_000_000
    print(f"WIREGUARD_{label}_MBIT_S={measured:.3f}")
    if measured <= 0:
        raise SystemExit(f"WireGuard {label} throughput measurement missing")
print("WIREGUARD_LOCAL_VETH_TUNNEL_PASS")
PY
