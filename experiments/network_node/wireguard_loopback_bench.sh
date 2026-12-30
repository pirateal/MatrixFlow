#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-.}"
mkdir -p "$OUT_DIR"
TMP="$(mktemp -d)"
ROUTER="mf-wg-router"
WORKER_A="mf-wg-a"
WORKER_B="mf-wg-b"
BRIDGE="mf-wg-br0"
cleanup() {
  ip netns exec "$WORKER_B" pkill iperf3 2>/dev/null || true
  ip netns del "$ROUTER" 2>/dev/null || true
  ip netns del "$WORKER_A" 2>/dev/null || true
  ip netns del "$WORKER_B" 2>/dev/null || true
  ip link del "$BRIDGE" 2>/dev/null || true
  rm -rf "$TMP"
}
trap cleanup EXIT

if ! modprobe wireguard 2>/dev/null; then echo "WIREGUARD_MODPROBE_UNAVAILABLE"; fi
if ! ip link add mf-wg-probe type wireguard 2>/dev/null; then
  echo "WIREGUARD_KERNEL_UNAVAILABLE"
  exit 0
fi
ip link del mf-wg-probe

ip netns add "$ROUTER"
ip netns add "$WORKER_A"
ip netns add "$WORKER_B"
ip link add "$BRIDGE" type bridge
ip link set "$BRIDGE" up

attach_ns() {
  local name="$1" address="$2" suffix="$3"
  local hostdev="vh-$suffix" nsdev="vn-$suffix"
  ip link add "$hostdev" type veth peer name "$nsdev"
  ip link set "$hostdev" master "$BRIDGE"
  ip link set "$hostdev" up
  ip link set "$nsdev" netns "$name"
  ip -n "$name" link set lo up
  ip -n "$name" addr add "$address/24" dev "$nsdev"
  ip -n "$name" link set "$nsdev" up
}
attach_ns "$ROUTER" 192.0.2.1 r
attach_ns "$WORKER_A" 192.0.2.2 a
attach_ns "$WORKER_B" 192.0.2.3 b

wg genkey > "$TMP/router.key"
wg genkey > "$TMP/a.key"
wg genkey > "$TMP/b.key"
R_PUB="$(wg pubkey < "$TMP/router.key")"
A_PUB="$(wg pubkey < "$TMP/a.key")"
B_PUB="$(wg pubkey < "$TMP/b.key")"

ip -n "$ROUTER" link add wg0 type wireguard
ip -n "$WORKER_A" link add wg0 type wireguard
ip -n "$WORKER_B" link add wg0 type wireguard

ip netns exec "$ROUTER" wg set wg0 private-key "$TMP/router.key" listen-port 51820

ip netns exec "$WORKER_A" wg set wg0 private-key "$TMP/a.key" listen-port 51821 \
  peer "$R_PUB" endpoint 192.0.2.1:51820 allowed-ips 10.240.0.0/24 persistent-keepalive 1
ip netns exec "$WORKER_B" wg set wg0 private-key "$TMP/b.key" listen-port 51822 \
  peer "$R_PUB" endpoint 192.0.2.1:51820 allowed-ips 10.240.0.0/24 persistent-keepalive 1

ip -n "$ROUTER" addr add 10.240.0.1/24 dev wg0
ip -n "$WORKER_A" addr add 10.240.0.2/24 dev wg0
ip -n "$WORKER_B" addr add 10.240.0.3/24 dev wg0
ip -n "$ROUTER" link set wg0 mtu 1420 up
ip -n "$WORKER_A" link set wg0 mtu 1420 up
ip -n "$WORKER_B" link set wg0 mtu 1420 up

# Build the same durable-registry snapshot consumed by the MatrixFlow runtime.
python3 - "$TMP/router-snapshot.json" "$A_PUB" "$B_PUB" <<'PY'
import json,sys
path,a,b=sys.argv[1:]
snapshot={"generation":1,"nodes":[
    {"node_id":"worker-a","role":"primary","public_key":a,
     "overlay_ip":"10.240.0.2","active":True},
    {"node_id":"worker-b","role":"primary","public_key":b,
     "overlay_ip":"10.240.0.3","active":True},
]}
with open(path,"w",encoding="utf-8") as stream:
    json.dump(snapshot,stream)
PY
# Apply the router peer allow-list and forwarding route through MatrixFlow's
# reconciler inside the router namespace, not through hand-written wg peers.
ip netns exec "$ROUTER" python3 experiments/network_node/wireguard_runtime.py \
  --snapshot "$TMP/router-snapshot.json" --interface wg0 --include-standby
ip netns exec "$ROUTER" sysctl -q -w net.ipv4.ip_forward=1

ip netns exec "$WORKER_A" ping -c 5 -W 2 10.240.0.3
ip netns exec "$WORKER_B" iperf3 -s -D -B 10.240.0.3 -p 5201
sleep 1
ip netns exec "$WORKER_A" iperf3 -c 10.240.0.3 -p 5201 -t 3 -P 4 -J > "$OUT_DIR/wireguard-ab.json"
ip netns exec "$WORKER_A" iperf3 -c 10.240.0.3 -p 5201 -t 3 -P 4 -R -J > "$OUT_DIR/wireguard-ba.json"
ip netns exec "$ROUTER" wg show wg0 > "$OUT_DIR/wireguard-router-state.txt"

python3 - "$OUT_DIR/wireguard-ab.json" "$OUT_DIR/wireguard-ba.json" <<'PY'
import json,sys
for label,path in zip(("A_TO_B_VIA_ROUTER","B_TO_A_VIA_ROUTER"),sys.argv[1:]):
    data=json.load(open(path))
    sent=data.get("end",{}).get("sum_sent",{}).get("bits_per_second",0)
    received=data.get("end",{}).get("sum_received",{}).get("bits_per_second",0)
    measured=max(sent,received)/1_000_000
    print(f"WIREGUARD_{label}_MBIT_S={measured:.3f}")
    if measured <= 0:
        raise SystemExit(f"WireGuard {label} throughput measurement missing")
print("WIREGUARD_THREE_NODE_HUB_ROUTING_PASS")
PY
