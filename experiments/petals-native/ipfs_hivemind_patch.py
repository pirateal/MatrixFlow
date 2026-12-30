#!/usr/bin/env python3
"""Bridge Petals DHT to public relay nodes without changing Petals DHT membership.

Two-phase transport bootstrap:
1. Join public IPFS/libp2p briefly and discover real AutoRelay circuit addresses.
2. Extract the relay peer multiaddresses, then start the operational Hivemind
   transport using Petals' normal initial_peers plus those relays as
   trusted_relays. Petals DHT bootstrap therefore remains on the original
   Petals swarm, while AutoRelay uses known public relay nodes.

The adapter is installed inside Hivemind's own DHT child process.
"""
from __future__ import annotations

import asyncio
import os

from hivemind import DHT as _HivemindDHT, P2P
from hivemind.dht.node import DHTNode
from multiaddr import Multiaddr, protocols

# Hivemind's P2P daemon uses this prefix to register its local stream handler.
# Hivemind 1.1.x uses multiaddr 0.3.x, whose fspath codec URL-decodes %2F;
# Hivemind 1.2-dev may resolve multiaddr 0.0.9, whose older fspath codec
# preserves percent escapes literally. Prefer the canonical encoded absolute
# form and fall back to //tmp for the legacy codec. On Linux both /tmp and
# //tmp resolve to the same absolute filesystem location.
_UNIX_SOCKET_SUFFIX = "tmp/hivemind-matrixflow-probe.sock"
_UNIX_SOCKET_PREFIX_CANDIDATES = (
    "/unix/%2Ftmp/hivemind-",
    "/unix//tmp/hivemind-",
)
_unix_probe = None
for _candidate_prefix in _UNIX_SOCKET_PREFIX_CANDIDATES:
    try:
        _candidate_probe = Multiaddr(_candidate_prefix + "matrixflow-probe.sock")
        _candidate_path = _candidate_probe.value_for_protocol(protocols.P_UNIX)
        _candidate_bytes = _candidate_probe.to_bytes()
    except Exception:
        continue
    if (
        _candidate_path.startswith("/")
        and _candidate_path.lstrip("/") == _UNIX_SOCKET_SUFFIX
        and b"/tmp/hivemind-matrixflow-probe.sock" in _candidate_bytes
    ):
        P2P._UNIX_SOCKET_PREFIX = _candidate_prefix
        _unix_probe = _candidate_probe
        print(
            "MFC_P2PD_UNIX_MADDR_ABSOLUTE_PATH=PASS "
            f"path={_candidate_path} prefix={_candidate_prefix}",
            flush=True,
        )
        break
if _unix_probe is None:
    raise RuntimeError(
        "Neither percent-encoded nor legacy double-slash UNIX multiaddr "
        "produced an absolute /tmp socket path"
    )



def _install_matrixflow_multiaddr_compat():
    """Teach the older Hivemind-pinned registry newer libp2p multiaddr protocols.

    Current libp2p peers may advertise WebRTC Direct or WebTransport addresses.
    Hivemind's pinned py-multiaddr revision predates protocol codes 280/281 and
    465/466. Register them locally without replacing Hivemind's Multiaddr API.
    """
    import base64
    import io
    import sys
    import types

    import varint
    from multiaddr.protocols import Protocol, REGISTRY

    codec_module_name = "multiaddr.codecs.matrixflow_certhash"
    codec_module = sys.modules.get(codec_module_name)
    if codec_module is None:
        codec_module = types.ModuleType(codec_module_name)
        codec_module.__package__ = "multiaddr.codecs"
        codec_module.SIZE = -1
        codec_module.IS_PATH = False

        def decode_certhash_text(value):
            if not isinstance(value, str) or not value.startswith("u"):
                raise ValueError("certhash must use base64url multibase prefix 'u'")
            encoded = value[1:]
            padding = "=" * ((4 - len(encoded) % 4) % 4)
            try:
                raw = base64.b64decode(encoded + padding, altchars=b"-_", validate=True)
            except Exception as exc:
                raise ValueError("invalid base64url certhash") from exc
            stream = io.BytesIO(raw)
            try:
                _hash_code = varint.decode_stream(stream)
                digest_length = varint.decode_stream(stream)
            except Exception as exc:
                raise ValueError("invalid multihash in certhash") from exc
            if digest_length <= 0 or len(stream.read()) != digest_length:
                raise ValueError("certhash multihash length does not match its digest")
            return raw

        def to_bytes(proto, value):
            return decode_certhash_text(value)

        def to_string(proto, raw):
            # Validate the binary multihash before emitting its multibase text form.
            stream = io.BytesIO(raw)
            try:
                _hash_code = varint.decode_stream(stream)
                digest_length = varint.decode_stream(stream)
            except Exception as exc:
                raise ValueError("invalid binary certhash multihash") from exc
            if digest_length <= 0 or len(stream.read()) != digest_length:
                raise ValueError("binary certhash length does not match its digest")
            return "u" + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

        codec_module.to_bytes = to_bytes
        codec_module.to_string = to_string
        sys.modules[codec_module_name] = codec_module

    missing = []
    for code, name, codec in (
        (280, "webrtc-direct", None),
        (281, "webrtc", None),
        (465, "webtransport", None),
        (466, "certhash", "matrixflow_certhash"),
    ):
        try:
            existing = REGISTRY.find_by_code(code)
        except Exception:
            missing.append(Protocol(code, name, codec))
        else:
            if existing.name != name:
                raise RuntimeError(
                    f"Multiaddr protocol code {code} is already registered as {existing.name!r}"
                )

    if missing:
        was_locked = bool(getattr(REGISTRY, "_locked", False))
        if was_locked:
            REGISTRY._locked = False
        try:
            for protocol in missing:
                REGISTRY.add(protocol)
        finally:
            if was_locked:
                REGISTRY.lock()

    # Round-trip a representative Go/libp2p WebTransport address. The
    # cert hash is a valid sha2-256 multihash: code 0x12, length 32, digest.
    digest = bytes(range(32))
    raw_multihash = bytes((0x12, 0x20)) + digest
    certhash = "u" + base64.urlsafe_b64encode(raw_multihash).decode("ascii").rstrip("=")
    test_address = (
        "/ip4/127.0.0.1/udp/4001/quic-v1/webtransport/certhash/" + certhash
    )
    parsed = Multiaddr(test_address)
    if str(parsed) != test_address:
        raise RuntimeError("WebTransport multiaddr string round-trip failed")
    if Multiaddr(parsed.to_bytes()).to_bytes() != parsed.to_bytes():
        raise RuntimeError("WebTransport multiaddr binary round-trip failed")
    webrtc_address = (
        "/ip4/127.0.0.1/udp/4001/webrtc-direct/certhash/"
        + certhash
        + "/p2p/12D3KooWNZPVCWb67M1pk8spbT1tSA7eRGFRPcQoSaXDsjDkkiWn"
    )
    webrtc_parsed = Multiaddr(webrtc_address)
    if str(webrtc_parsed) != webrtc_address:
        raise RuntimeError("WebRTC Direct multiaddr string round-trip failed")
    if Multiaddr(webrtc_parsed.to_bytes()).to_bytes() != webrtc_parsed.to_bytes():
        raise RuntimeError("WebRTC Direct multiaddr binary round-trip failed")
    print("MFC_MULTIADDR_COMPAT=PASS codes=280,281,465,466", flush=True)


_install_matrixflow_multiaddr_compat()


_ORIGINAL_DHTNODE_CREATE = DHTNode.create.__func__


async def _wait_for_circuits(p2p, timeout_seconds: int, label: str):
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    last_visible = []
    last_peers = []
    while asyncio.get_running_loop().time() < deadline:
        last_visible = [
            str(addr) for addr in await p2p.get_visible_maddrs(latest=True)
        ]
        last_peers = await p2p.list_peers()
        circuits = [
            addr for addr in last_visible if "/p2p-circuit/" in addr
        ]
        print(
            f"{label}_RELAY_CHECK peers={len(last_peers)} circuits={len(circuits)}",
            flush=True,
        )
        if circuits:
            return last_visible, circuits, last_peers
        await asyncio.sleep(3)
    raise TimeoutError(
        f"{label}: no /p2p-circuit address within {timeout_seconds}s; "
        f"visible={last_visible!r} peers={[str(p.peer_id) for p in last_peers]!r}"
    )


async def _matrixflow_dhtnode_create(cls, p2p=None, initial_peers=None, **kwargs):
    static_relay_text = os.environ.get("MFC_STATIC_RELAY_ADDRESSES", "").strip()
    static_relay_addresses = [
        address.strip()
        for address in static_relay_text.split(",")
        if address.strip()
    ]
    # Petals/Hivemind may explicitly pass use_ipfs=True even when the workflow
    # has supplied relay peers that were already tested with this transport.
    # Prefer those pinned peers: dynamic IPFS AutoRelay discovery is unreliable
    # on ephemeral GitHub runners and can wait forever for an inbound circuit.
    # Dynamic discovery remains the fallback when no static peers are supplied.
    use_ipfs = bool(kwargs.get("use_ipfs", False)) and not static_relay_addresses
    print(
        "MFC_RELAY_BOOTSTRAP_MODE="
        + ("dynamic-ipfs" if use_ipfs else "static-tested" if static_relay_addresses else "native"),
        flush=True,
    )
    if p2p is not None or (not use_ipfs and not static_relay_addresses) or not initial_peers:
        return await _ORIGINAL_DHTNODE_CREATE(
            cls, p2p=p2p, initial_peers=initial_peers, **kwargs
        )

    print("MFC_DHT_CHILD_PATCH_INSTALLED=PASS", flush=True)
    print("MFC_PETALS_INITIAL_PEERS=" + repr(list(initial_peers)), flush=True)

    # Consume parameters that belong to P2P.create rather than DHTNode.create.
    p2p_options = {
        "use_relay": kwargs.pop("use_relay", True),
        "use_auto_relay": kwargs.pop("use_auto_relay", True),
        "host_maddrs": kwargs.pop("host_maddrs", ["/ip4/0.0.0.0/tcp/0"]),
        "announce_maddrs": kwargs.pop("announce_maddrs", None),
        "identity_path": kwargs.pop("identity_path", None),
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
    }
    kwargs.pop("use_ipfs", None)
    discovery_p2p = None
    operational_p2p = None

    try:
        if use_ipfs:
            # Dynamic mode: use public IPFS/libp2p only to discover relay nodes.
            discovery_p2p = await P2P.create(
                use_ipfs=True,
                use_relay=True,
                use_auto_relay=True,
                host_maddrs=p2p_options["host_maddrs"],
                startup_timeout=p2p_options["startup_timeout"],
                force_reachability="private",
                dht_mode="client",
                idle_timeout=p2p_options["idle_timeout"],
            )
            print("MFC_RELAY_DISCOVERY_PEER_ID=" + str(discovery_p2p.peer_id), flush=True)
            _visible, circuits, _peers = await _wait_for_circuits(
                discovery_p2p, 180, "MFC_IPFS_DISCOVERY"
            )

            # Prefer one IPv4/TCP multiaddress per relay identity.
            relay_by_peer = {}
            for address in circuits:
                relay_address = address.split("/p2p-circuit", 1)[0]
                if "/ip4/" not in relay_address or "/tcp/" not in relay_address:
                    continue
                if "/p2p/" not in relay_address:
                    continue
                relay_peer_id = relay_address.rsplit("/p2p/", 1)[-1]
                relay_by_peer.setdefault(relay_peer_id, relay_address)
            relay_addresses = list(relay_by_peer.values())[:3]
            if not relay_addresses:
                raise RuntimeError(
                    "IPFS discovered circuits but no distinct IPv4/TCP relay peer addresses"
                )
            print("MFC_TRUSTED_RELAY_SOURCE=dynamic-ipfs", flush=True)
            await discovery_p2p.shutdown()
            discovery_p2p = None
        else:
            # Static mode: use relay peers already proven in a previous
            # two-worker Petals/Hivemind DHT exchange; no IPFS discovery phase.
            relay_addresses = static_relay_addresses
            print("MFC_TRUSTED_RELAY_SOURCE=static-tested", flush=True)

        print("MFC_TRUSTED_RELAY_PEER_COUNT=" + str(len(relay_addresses)), flush=True)
        print("MFC_TRUSTED_RELAY_ADDRESSES=" + repr(relay_addresses), flush=True)

        # Preserve the original Petals bootstrap swarm and use the known
        # public relay peers as trusted AutoRelay candidates.
        operational_p2p = await P2P.create(
            initial_peers=initial_peers,
            trusted_relays=[Multiaddr(addr) for addr in relay_addresses],
            **p2p_options,
        )
        print("MFC_PETALS_TRANSPORT_PEER_ID=" + str(operational_p2p.peer_id), flush=True)
        print(
            "MFC_PETALS_TRANSPORT_PEERS="
            + repr([str(peer.peer_id) for peer in await operational_p2p.list_peers()]),
            flush=True,
        )

        require_relay_circuit = os.environ.get("MFC_REQUIRE_RELAY_CIRCUIT", "1") != "0"
        if require_relay_circuit:
            visible, circuits, peers = await _wait_for_circuits(
                operational_p2p, 180, "MFC_PETALS_TRANSPORT"
            )
        else:
            # A client does not need to reserve an inbound circuit itself.
            # It must have the Petals bootstrap and at least one trusted relay
            # connected so it can dial server multiaddresses through relay.
            expected_bootstrap = {
                Multiaddr(address)["p2p"] for address in initial_peers
            }
            expected_relays = {
                Multiaddr(address)["p2p"] for address in relay_addresses
            }
            deadline = asyncio.get_running_loop().time() + 120
            visible, circuits, peers = [], [], []
            while asyncio.get_running_loop().time() < deadline:
                visible = [
                    str(addr) for addr in await operational_p2p.get_visible_maddrs(latest=True)
                ]
                peers = await operational_p2p.list_peers()
                connected = {str(peer.peer_id) for peer in peers}
                bootstrap_ready = expected_bootstrap.issubset(connected)
                relay_ready = bool(expected_relays.intersection(connected))
                print(
                    f"MFC_PETALS_CLIENT_READY_CHECK peers={len(connected)} "
                    f"bootstrap={bootstrap_ready} relay={relay_ready}",
                    flush=True,
                )
                if bootstrap_ready and relay_ready:
                    break
                await asyncio.sleep(3)
            else:
                raise TimeoutError(
                    "Petals client did not connect to bootstrap and a trusted relay"
                )
            circuits = [
                address for address in visible if "/p2p-circuit/" in address
            ]

        print("MFC_PETALS_TRANSPORT_MADDRS=" + repr(visible), flush=True)
        print("MFC_PETALS_TRANSPORT_CIRCUITS=" + str(len(circuits)), flush=True)

        # Now Hivemind uses the same operational P2P object and its original
        # Petals initial_peers to perform the normal DHT PING bootstrap.
        node = await _ORIGINAL_DHTNODE_CREATE(
            cls,
            p2p=operational_p2p,
            initial_peers=initial_peers,
            **kwargs,
        )
        node._should_shutdown_p2p = True
        print("MFC_PETALS_DHT_BOOTSTRAP=PASS", flush=True)
        return node
    except Exception as exc:
        print(f"MFC_IPFS_DHTNODE_SETUP_ERROR={type(exc).__name__}: {exc}", flush=True)
        if discovery_p2p is not None:
            try:
                await discovery_p2p.shutdown()
            except Exception as shutdown_exc:
                print(
                    f"MFC_DISCOVERY_SHUTDOWN_ERROR={type(shutdown_exc).__name__}: {shutdown_exc}",
                    flush=True,
                )
        if operational_p2p is not None:
            try:
                await operational_p2p.shutdown()
            except Exception as shutdown_exc:
                print(
                    f"MFC_OPERATIONAL_SHUTDOWN_ERROR={type(shutdown_exc).__name__}: {shutdown_exc}",
                    flush=True,
                )
        # Hivemind forwards child-process exceptions over a multiprocessing
        # queue. Some Multiaddr exception classes are not safely pickleable;
        # wrap them in a plain RuntimeError so the original diagnostic message
        # survives instead of becoming a secondary StringParseError TypeError.
        raise RuntimeError(
            f"MatrixFlow DHT setup failed: {type(exc).__name__}: {exc}"
        ) from exc


class MatrixFlowIPFSDHT(_HivemindDHT):
    """Original Hivemind DHT with MatrixFlow-discovered trusted relay peers."""

    def run(self):
        # Install the adapter inside the multiprocessing child.
        DHTNode.create = classmethod(_matrixflow_dhtnode_create)
        print("MFC_DHT_CHILD_PATCH_INSTALLED=PASS", flush=True)
        super().run()

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("use_ipfs", not bool(os.environ.get("MFC_STATIC_RELAY_ADDRESSES")) )
        kwargs.setdefault("use_relay", True)
        kwargs.setdefault("use_auto_relay", True)
        kwargs.setdefault("host_maddrs", ["/ip4/0.0.0.0/tcp/0"])
        kwargs.setdefault("force_reachability", "private")
        kwargs.setdefault("dht_mode", "client")
        kwargs.setdefault("startup_timeout", 180)
        kwargs.setdefault("idle_timeout", 180)
        super().__init__(*args, **kwargs)
