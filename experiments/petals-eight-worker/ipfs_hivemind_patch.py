#!/usr/bin/env python3
"""Bridge Petals' Hivemind DHT bootstrap to IPFS-bootstrapped libp2p.

IPFS bootstraps the transport and AutoRelay. Petals initial_peers remain the
Hivemind DHT bootstrap. We explicitly connect the transport to those peers
before Hivemind issues DHT PING RPCs, and log each stage for diagnosis.
"""
from __future__ import annotations

import asyncio
import socket

from hivemind import DHT as _HivemindDHT, P2P
from hivemind.dht.node import DHTNode
from hivemind.p2p.p2p_daemon_bindings.datastructures import PeerID
from multiaddr import Multiaddr


_ORIGINAL_DHTNODE_CREATE = DHTNode.create.__func__


async def _matrixflow_dhtnode_create(cls, p2p=None, initial_peers=None, **kwargs):
    use_ipfs = bool(kwargs.get("use_ipfs", False))
    if p2p is not None or not use_ipfs or not initial_peers:
        return await _ORIGINAL_DHTNODE_CREATE(
            cls, p2p=p2p, initial_peers=initial_peers, **kwargs
        )

    print("MFC_IPFS_DHTNODE_PATCH_ENTERED=1", flush=True)
    print("MFC_PETALS_INITIAL_PEERS=" + repr(list(initial_peers)), flush=True)

    p2p_options = {
        "use_ipfs": kwargs.pop("use_ipfs"),
        "use_relay": kwargs.pop("use_relay", True),
        "use_auto_relay": kwargs.pop("use_auto_relay", True),
        "host_maddrs": kwargs.pop("host_maddrs", ["/ip4/0.0.0.0/tcp/0"]),
        "announce_maddrs": kwargs.pop("announce_maddrs", None),
        "startup_timeout": kwargs.pop("startup_timeout", 180),
        "force_reachability": kwargs.pop("force_reachability", "private"),
        "dht_mode": kwargs.pop(
            "dht_mode", "client" if kwargs.get("client_mode", False) else "server"
        ),
        "auto_nat": kwargs.pop("auto_nat", True),
        "nat_port_map": kwargs.pop("nat_port_map", True),
        "idle_timeout": kwargs.pop("idle_timeout", 180),
        "conn_manager": kwargs.pop("conn_manager", True),
        "tls": kwargs.pop("tls", True),
        "trusted_relays": kwargs.pop("trusted_relays", None),
    }

    p2p = await P2P.create(**p2p_options)
    try:
        print("MFC_IPFS_P2P_ID=" + str(p2p.peer_id), flush=True)

        # P2P.create starts the daemon before AutoRelay has necessarily found
        # a relay. Wait for the libp2p bootstrap and a public circuit address
        # before attempting any application peer dials.
        relay_deadline = asyncio.get_running_loop().time() + 180
        visible = []
        circuits = []
        connected_peers = []
        while asyncio.get_running_loop().time() < relay_deadline:
            visible = [
                str(addr) for addr in await p2p.get_visible_maddrs(latest=True)
            ]
            circuits = [
                addr for addr in visible if "/p2p-circuit/" in addr
            ]
            connected_peers = await p2p.list_peers()
            print(
                f"MFC_IPFS_READY_CHECK peers={len(connected_peers)} "
                f"circuits={len(circuits)}",
                flush=True,
            )
            if connected_peers and circuits:
                break
            await asyncio.sleep(3)

        peer_ids_before = [str(peer.peer_id) for peer in connected_peers]
        print("MFC_IPFS_VISIBLE_MADDRS=" + repr(visible), flush=True)
        print("MFC_IPFS_CONNECTED_PEERS=" + repr(peer_ids_before), flush=True)
        print("MFC_IPFS_RELAY_CIRCUIT_COUNT=" + str(len(circuits)), flush=True)
        if not circuits:
            raise TimeoutError(
                "IPFS AutoRelay did not publish a /p2p-circuit address within 180 seconds"
            )

        for address in initial_peers:
            multiaddr = Multiaddr(address)
            peer_id = PeerID.from_base58(multiaddr["p2p"])
            port = int(multiaddr["tcp"])
            dns_host = multiaddr["dns"] or multiaddr["dns4"] or multiaddr["dns6"]
            resolved = socket.getaddrinfo(
                dns_host, port, family=socket.AF_INET, type=socket.SOCK_STREAM
            )
            dial_addrs = []
            for _family, _socktype, _proto, _canonname, sockaddr in resolved:
                candidate = Multiaddr(
                    f"/ip4/{sockaddr[0]}/tcp/{port}/p2p/{peer_id.to_base58()}"
                )
                if candidate not in dial_addrs:
                    dial_addrs.append(candidate)
            if not dial_addrs:
                raise RuntimeError(f"No IPv4 addresses resolved for Petals bootstrap {dns_host}")
            print(
                f"MFC_PETALS_BOOTSTRAP_DIAL_START peer={peer_id} "
                f"dns={dns_host} addrs={[str(addr) for addr in dial_addrs]}",
                flush=True,
            )
            await p2p._client.connect(peer_id, dial_addrs)
            peers = await p2p.list_peers()
            peer_ids = [str(peer.peer_id) for peer in peers]
            print("MFC_P2P_CONNECTED_PEERS=" + repr(peer_ids), flush=True)
            if not any(peer.peer_id == peer_id for peer in peers):
                raise RuntimeError(
                    f"Explicit libp2p dial returned but peer {peer_id} is absent from list_peers"
                )
            print("MFC_PETALS_BOOTSTRAP_DIAL=PASS", flush=True)

        node = await _ORIGINAL_DHTNODE_CREATE(
            cls,
            p2p=p2p,
            initial_peers=initial_peers,
            **kwargs,
        )
        node._should_shutdown_p2p = True
        print("MFC_PETALS_DHT_BOOTSTRAP=PASS", flush=True)
        return node
    except Exception as exc:
        print(f"MFC_IPFS_DHTNODE_SETUP_ERROR={type(exc).__name__}: {exc}", flush=True)
        try:
            await p2p.shutdown()
        except Exception as shutdown_exc:
            print(
                f"MFC_IPFS_P2P_SHUTDOWN_ERROR={type(shutdown_exc).__name__}: {shutdown_exc}",
                flush=True,
            )
        raise


class MatrixFlowIPFSDHT(_HivemindDHT):
    """Original Hivemind DHT with IPFS bootstrap and explicit Petals peer dials."""

    def run(self):
        # Hivemind runs its DHT in a dedicated multiprocessing child. Install
        # the adapter here so it is active regardless of fork/spawn semantics.
        DHTNode.create = classmethod(_matrixflow_dhtnode_create)
        print("MFC_DHT_CHILD_PATCH_INSTALLED=PASS", flush=True)
        super().run()

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("use_ipfs", True)
        kwargs.setdefault("use_relay", True)
        kwargs.setdefault("use_auto_relay", True)
        kwargs.setdefault("host_maddrs", ["/ip4/0.0.0.0/tcp/0"])
        kwargs.setdefault("force_reachability", "private")
        kwargs.setdefault("dht_mode", "client")
        kwargs.setdefault("startup_timeout", 180)
        kwargs.setdefault("idle_timeout", 180)
        super().__init__(*args, **kwargs)
