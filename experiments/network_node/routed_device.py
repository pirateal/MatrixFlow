#!/usr/bin/env python3
"""MatrixFlow user-space routed device over authenticated worker transports.

This is a policy-limited TCP service router, not a kernel TUN/IP router.
Workers are addressed by stable virtual IPv4 identities. Only explicitly
registered service ports can be opened. Transport adapters are injected so
existing MuxTunnel/reverse-link and future direct/HTTPS paths can be reused.
"""
from dataclasses import dataclass
import ipaddress
import threading
import time

from virtual_port_map import VirtualPortRegistry


@dataclass(frozen=True)
class WorkerSession:
    worker_id: str
    virtual_ip: str
    run_id: str
    session_id: str
    expires_at: float


class RouteError(PermissionError):
    pass


class TransportSelector:
    """Choose the best healthy transport without exposing it to applications."""

    ORDER = ("direct", "mux", "https")

    def __init__(self, adapters):
        self.adapters = dict(adapters)
        self.health = {name: True for name in self.ORDER}

    def set_health(self, name, healthy):
        if name not in self.ORDER:
            raise ValueError("unknown transport")
        self.health[name] = bool(healthy)

    def open_stream(self, target_worker, service, timeout=10):
        for name in self.ORDER:
            adapter = self.adapters.get(name)
            if self.health.get(name) and adapter is not None:
                try:
                    stream = adapter.open_stream(target_worker, service, timeout)
                    return name, stream
                except (OSError, TimeoutError, ConnectionError):
                    self.health[name] = False
        raise ConnectionError("no healthy MatrixFlow transport is available")


class MatrixFlowRoutedDevice:
    """Stable virtual worker addressing and allowlisted TCP service routing.

    Authentication is deliberately bound to an already-verified transport
    principal. This class does not accept credentials or authenticate TLS.
    """

    def __init__(self, workers, port_services, network="10.64.0.0/16",
                 run_id="local", lease_seconds=90, clock=time.monotonic, registry=None):
        self.registry = registry or VirtualPortRegistry(
            workers, network=network, port_services=port_services
        )
        self.run_id = str(run_id)
        self.lease_seconds = max(5, float(lease_seconds))
        self.clock = clock
        self._sessions = {}
        self._lock = threading.RLock()

    def register_authenticated_worker(self, authenticated_principal,
                                      worker_id, run_id, session_id):
        """Register only when the transport's verified principal matches."""
        if not isinstance(authenticated_principal, str) or not authenticated_principal:
            raise RouteError("missing authenticated transport principal")
        if authenticated_principal != worker_id:
            raise RouteError("authenticated principal does not match worker ID")
        if str(run_id) != self.run_id:
            raise RouteError("worker belongs to a different workflow run")
        if not isinstance(session_id, str) or not session_id or len(session_id) > 128:
            raise RouteError("invalid worker session ID")
        address = self.registry.address_for(worker_id)
        with self._lock:
            self._sessions[worker_id] = WorkerSession(
                worker_id, address, self.run_id, session_id,
                self.clock() + self.lease_seconds
            )
        return address

    def renew_lease(self, authenticated_principal, session_id):
        with self._lock:
            current = self._sessions.get(authenticated_principal)
            if current is None or current.session_id != session_id:
                raise RouteError("worker session is not current")
            self._sessions[authenticated_principal] = WorkerSession(
                current.worker_id, current.virtual_ip, current.run_id,
                current.session_id, self.clock() + self.lease_seconds
            )

    def unregister_worker(self, authenticated_principal, session_id):
        with self._lock:
            current = self._sessions.get(authenticated_principal)
            if current is None or current.session_id != session_id:
                return False
            del self._sessions[authenticated_principal]
            return True

    def expire_sessions(self):
        now = self.clock()
        with self._lock:
            expired = [
                worker for worker, session in self._sessions.items()
                if session.expires_at <= now
            ]
            for worker in expired:
                del self._sessions[worker]
        return expired

    def snapshot(self):
        self.expire_sessions()
        with self._lock:
            return {
                "network": self.registry.snapshot()["network"],
                "workers": {
                    worker: {
                        "virtual_ip": session.virtual_ip,
                        "run_id": session.run_id,
                        "session_id": session.session_id,
                        "lease_expires_in": max(0, round(session.expires_at - self.clock(), 3)),
                    }
                    for worker, session in sorted(self._sessions.items())
                },
                "services": dict(self.registry.port_services),
            }

    def resolve(self, source_worker, destination_ip, destination_port):
        self.expire_sessions()
        with self._lock:
            source = self._sessions.get(source_worker)
            if source is None:
                raise RouteError("source worker is not authenticated or its lease expired")
            try:
                target_worker, service = self.registry.resolve(destination_ip, destination_port)
            except PermissionError as exc:
                raise RouteError(str(exc)) from exc
            target = self._sessions.get(target_worker)
            if target is None:
                raise ConnectionError("destination worker is offline or unregistered")
            if source_worker == target_worker:
                raise RouteError("self-routing is not supported by this device")
            return {
                "source_worker": source_worker,
                "destination_worker": target_worker,
                "destination_ip": target.virtual_ip,
                "destination_port": destination_port,
                "service": service,
                "run_id": self.run_id,
            }

    def resolve_worker(self, source_worker, destination_ip):
        """Authorize an L3 destination using the same live worker registry."""
        self.expire_sessions()
        with self._lock:
            source = self._sessions.get(source_worker)
            if source is None:
                raise RouteError("source worker is not authenticated or its lease expired")
            try:
                target_worker = self.registry.worker_for_address(destination_ip)
            except PermissionError as exc:
                raise RouteError(str(exc)) from exc
            target = self._sessions.get(target_worker)
            if target is None:
                raise ConnectionError("destination worker is offline or unregistered")
            if source_worker == target_worker:
                raise RouteError("self-routing is not supported by this device")
            return {
                "source_worker": source_worker,
                "destination_worker": target_worker,
                "destination_ip": target.virtual_ip,
                "run_id": self.run_id,
            }

    def open_stream(self, source_worker, destination_ip, destination_port,
                    transport_selector, timeout=10):
        route = self.resolve(source_worker, destination_ip, destination_port)
        transport, stream = transport_selector.open_stream(
            route["destination_worker"], route["service"], timeout
        )
        return {"route": route, "transport": transport, "stream": stream}

class ReverseLinkMuxAdapter:
    """Adapt existing reverse_tcp_bridge MuxTunnel to routed-device opens.

    BridgeController.route_open already understands kind=vport, resolves the
    destination virtual IP/port, and opens the named service over the target
    worker's authenticated reverse link.
    """

    def __init__(self, source_mux, address_by_worker, service_ports):
        self.source_mux = source_mux
        self.address_by_worker = dict(address_by_worker)
        self.service_ports = dict(service_ports)

    def open_stream(self, target_worker, service, timeout=10):
        if target_worker not in self.address_by_worker:
            raise RouteError("target worker has no registered virtual address")
        matching = [port for port, name in self.service_ports.items() if name == service]
        if len(matching) != 1:
            raise RouteError("service must map to exactly one virtual TCP port")
        return self.source_mux.open_stream({
            "kind": "vport", "address": self.address_by_worker[target_worker],
            "port": matching[0],
        }, timeout=timeout)

