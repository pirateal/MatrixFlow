#!/usr/bin/env python3
"""Live Linux TUN -> MFC1 relay -> Linux TUN integration test.

Runs two independent TUN endpoints on one Linux host. UDP sockets use real
kernel routing; the IP packets are carried through MVT1 frames and the MFC1
authenticated relay. This validates the data path, but not cross-runner NAT.
"""
from __future__ import annotations

import ipaddress
import select
import socket
import subprocess
import threading
import time
import uuid

from agent import NetworkAgent
from controller import ControllerState, NetworkControllerServer
from ip_packet import Packet, decode_packet, encode_packet
from tun_adapter import LinuxTun

ALICE_TOKEN = "alice-token-for-live-tun-relay-012345"
BOB_TOKEN = "bob-token-for-live-tun-relay-012345"
A_IP = "198.18.0.1"
B_IP = "198.18.0.2"
PORT_A = 23001
PORT_B = 23002
CONTENT_TYPE = "application/vnd.matrixflow.mvt1"


def ip_fields(raw: bytes):
    if not raw:
        raise RuntimeError("empty packet read from TUN")
    version = raw[0] >> 4
    # Linux may emit IPv6 neighbour-discovery/control packets when the
    # interface is brought up. This integration gate deliberately tests IPv4
    # UDP, so ignore IPv6 rather than treating it as a tunnel failure.
    if version == 6:
        return None
    if len(raw) < 20 or version != 4:
        raise RuntimeError(f"expected IPv4 or IPv6 packet, got {raw[:12].hex()}")
    ihl = (raw[0] & 0x0F) * 4
    if ihl < 20 or len(raw) < ihl:
        raise RuntimeError("invalid IPv4 header length")
    return (
        ipaddress.ip_address(raw[12:16]),
        ipaddress.ip_address(raw[16:20]),
        raw[9],
        raw[8],
    )

class TunRelayNode:
    def __init__(self, node_id, token, peer_id, peer_ip, local_ip, tun, agent_send, agent_recv):
        self.node_id = node_id
        self.token = token
        self.peer_id = peer_id
        self.peer_ip = ipaddress.ip_address(peer_ip)
        self.local_ip = ipaddress.ip_address(local_ip)
        self.tun = tun
        self.agent_send = agent_send
        self.agent_recv = agent_recv
        self.stop_event = threading.Event()
        self.errors = []
        self.seen = set()
        self.reader = threading.Thread(target=self._read_tun, daemon=True)
        self.receiver = threading.Thread(target=self._receive_relay, daemon=True)

    def start(self):
        self.reader.start()
        self.receiver.start()

    def _read_tun(self):
        while not self.stop_event.is_set():
            try:
                ready, _, _ = select.select([self.tun.fd], [], [], 0.2)
                if not ready:
                    continue
                raw = self.tun.read_packet(65535)
                fields = ip_fields(raw)
                if fields is None:
                    continue
                src, dst, proto, ttl = fields
                # This test is a point-to-point IPv4 UDP gate; ignore any
                # unrelated IPv4 control packet that is not for our peer.
                if src != self.local_ip or dst != self.peer_ip:
                    continue
                packet = Packet(src, dst, proto, ttl, int(uuid.uuid4().hex[:16], 16), raw)
                frame = encode_packet(packet, max_packet_bytes=65535)
                self.agent_send.send(
                    self.peer_id, frame, CONTENT_TYPE,
                    message_id="tun-" + uuid.uuid4().hex,
                )
            except Exception as exc:
                if not self.stop_event.is_set():
                    self.errors.append(f"{self.node_id} TUN reader: {exc}")
                    self.stop_event.set()

    def _receive_relay(self):
        while not self.stop_event.is_set():
            try:
                incoming = self.agent_recv.receive(2)
                if incoming is None:
                    continue
                metadata, frame = incoming
                try:
                    if metadata.get("from") != self.peer_id or metadata.get("content_type") != CONTENT_TYPE:
                        raise RuntimeError("unexpected relay identity or content type")
                    packet = decode_packet(frame, max_packet_bytes=65535)
                    if packet.destination != self.local_ip:
                        raise RuntimeError(f"packet addressed to {packet.destination}, not {self.local_ip}")
                    if packet.source != self.peer_ip:
                        raise RuntimeError(f"packet source {packet.source} is not peer {self.peer_ip}")
                    if packet.packet_id not in self.seen:
                        self.seen.add(packet.packet_id)
                        self.tun.write_packet(packet.payload)
                finally:
                    self.agent_recv.acknowledge(metadata["message_id"])
            except Exception as exc:
                if not self.stop_event.is_set():
                    self.errors.append(f"{self.node_id} relay receiver: {exc}")
                    self.stop_event.set()

    def close(self):
        self.stop_event.set()
        self.reader.join(timeout=2)
        self.receiver.join(timeout=2)
        self.agent_send.close()
        self.agent_recv.close()


def ns_run(namespace, *args, **kwargs):
    return subprocess.run(["ip", "netns", "exec", namespace, *args], **kwargs)


def configure(namespace, tun, address, peer):
    ns_run(namespace, "ip", "link", "set", "dev", tun.name, "mtu", "1300", "up", check=True)
    ns_run(namespace, "ip", "addr", "add", f"{address}/32", "dev", tun.name, check=True)
    ns_run(namespace, "ip", "route", "add", f"{peer}/32", "dev", tun.name, check=True)


def main():
    users = {
        "alice": {"token": ALICE_TOKEN, "allow": ["bob"]},
        "bob": {"token": BOB_TOKEN, "allow": ["alice"]},
    }
    state = ControllerState(users, max_payload_bytes=128 * 1024, max_queue_depth=64)
    server = NetworkControllerServer(("127.0.0.1", 0), state)
    server_thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    server_thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"

    tun_a = tun_b = None
    node_a = node_b = None
    sockets = []
    namespaces = ["mvtcp-a-" + uuid.uuid4().hex[:6], "mvtcp-b-" + uuid.uuid4().hex[:6]]
    echo_process = None
    try:
        subprocess.run(["ip", "netns", "add", namespaces[0]], check=True)
        subprocess.run(["ip", "netns", "add", namespaces[1]], check=True)
        tun_a = LinuxTun("mfa%d", mtu=1300)
        tun_b = LinuxTun("mfb%d", mtu=1300)
        subprocess.run(["ip", "link", "set", "dev", tun_a.name, "netns", namespaces[0]], check=True)
        subprocess.run(["ip", "link", "set", "dev", tun_b.name, "netns", namespaces[1]], check=True)
        configure(namespaces[0], tun_a, A_IP, B_IP)
        configure(namespaces[1], tun_b, B_IP, A_IP)

        agents = []
        for user, token in (("alice", ALICE_TOKEN), ("bob", BOB_TOKEN)):
            send_agent = NetworkAgent(base_url, user, token)
            recv_agent = NetworkAgent(base_url, user, token)
            send_agent.connect()
            recv_agent.connect()
            agents.append((send_agent, recv_agent))

        node_a = TunRelayNode("alice", ALICE_TOKEN, "bob", B_IP, A_IP, tun_a, *agents[0])
        node_b = TunRelayNode("bob", BOB_TOKEN, "alice", A_IP, B_IP, tun_b, *agents[1])
        node_a.start()
        node_b.start()

        # Separate network namespaces prevent Linux's local-address table from
        # short-circuiting traffic between the two virtual endpoints.
        echo_code = (
            "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); "
            f"s.bind(('{B_IP}',{PORT_B})); "
            "d,a=s.recvfrom(2048); "
            "assert d==b'matrixflow-live-tun-ping', (d,a); "
            f"s.sendto(b'matrixflow-live-tun-pong',('{A_IP}',{PORT_A})); "
            "print('UDP_ECHO_OK', flush=True)"
        )
        echo_process = subprocess.Popen(
            ["ip", "netns", "exec", namespaces[1], "python3", "-c", echo_code],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        time.sleep(0.25)
        client_code = (
            "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); "
            "s.settimeout(8); "
            f"s.bind(('{A_IP}',{PORT_A})); "
            f"s.sendto(b'matrixflow-live-tun-ping',('{B_IP}',{PORT_B})); "
            "d,a=s.recvfrom(2048); "
            "assert d==b'matrixflow-live-tun-pong', (d,a); "
            "print('UDP_CLIENT_OK', flush=True)"
        )
        client = ns_run(namespaces[0], "python3", "-c", client_code,
                        capture_output=True, text=True, timeout=12)
        if client.returncode != 0:
            raise RuntimeError(f"namespace UDP client failed: {client.stderr}")
        echo_out, echo_err = echo_process.communicate(timeout=3)
        if echo_process.returncode != 0:
            raise RuntimeError(f"namespace UDP echo failed: {echo_err}")
        if "UDP_CLIENT_OK" not in client.stdout or "UDP_ECHO_OK" not in echo_out:
            raise RuntimeError("namespace UDP endpoints did not confirm both directions")

        if node_a.errors or node_b.errors:
            raise RuntimeError("; ".join(node_a.errors + node_b.errors))
        if state.total_acknowledged < 2:
            raise RuntimeError(f"expected at least 2 acknowledged relay packets, got {state.total_acknowledged}")
        print("MVTCP_LIVE_TUN_RELAY=PASS")
        print(f"interfaces={tun_a.name},{tun_b.name} mtu=1300")
        print("udp_a_to_b=PASS payload_bytes=24")
        print("udp_b_to_a=PASS payload_bytes=25")
        print(f"relay_acknowledged={state.total_acknowledged}")
    finally:
        for sock in sockets:
            sock.close()
        if echo_process and echo_process.poll() is None:
            echo_process.terminate()
            try:
                echo_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                echo_process.kill()
        if node_a:
            node_a.close()
        if node_b:
            node_b.close()
        for tun in (tun_a, tun_b):
            if tun:
                tun.close()
        for namespace in namespaces:
            subprocess.run(["ip", "netns", "del", namespace], check=False, capture_output=True)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


if __name__ == "__main__":
    main()
