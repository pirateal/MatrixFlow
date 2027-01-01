#!/usr/bin/env python3
"""Stable controller-namespace worker addresses and explicit TCP service policy."""
import ipaddress


class VirtualPortRegistry:
    """Resolve a virtual IPv4 address + TCP port to an authenticated worker service.

    Addresses are stable for a fixed ordered worker list and subnet. Only exact
    configured ports are routable; this is not an IP router or public gateway.
    """

    def __init__(self, workers, network="10.254.0.0/24",
                 port_services=None, addresses=None):
        self.workers = tuple(workers)
        if not self.workers or len(set(self.workers)) != len(self.workers):
            raise ValueError("worker list must be non-empty and unique")
        self.network = ipaddress.ip_network(network, strict=True)
        if self.network.version != 4 or self.network.num_addresses < len(self.workers) + 2:
            raise ValueError("virtual subnet must be IPv4 with enough host addresses")
        self.port_services = dict(port_services or {19391: "echo"})
        if not self.port_services:
            raise ValueError("at least one virtual TCP service port is required")
        for port, service in self.port_services.items():
            if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
                raise ValueError("service ports must be TCP ports in 1..65535")
            if not isinstance(service, str) or not service or len(service) > 64:
                raise ValueError("service names must be short non-empty strings")
        if addresses is None:
            hosts = iter(self.network.hosts())
            self._addresses = {worker: str(next(hosts)) for worker in self.workers}
        else:
            if not isinstance(addresses, dict) or set(addresses) != set(self.workers):
                raise ValueError("explicit address map must cover every worker exactly once")
            normalized = {}
            for worker in self.workers:
                try:
                    address = ipaddress.ip_address(addresses[worker])
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid virtual worker address") from exc
                if address.version != 4 or address not in self.network or address in (
                    self.network.network_address, self.network.broadcast_address
                ):
                    raise ValueError("virtual worker address must be a usable host in the subnet")
                normalized[worker] = str(address)
            if len(set(normalized.values())) != len(normalized):
                raise ValueError("virtual worker addresses must be unique")
            self._addresses = normalized
        self.addresses = dict(self._addresses)
        self._workers_by_address = {address: worker
                                    for worker, address in self._addresses.items()}

    def address_for(self, worker_id):
        try:
            return self._addresses[worker_id]
        except KeyError as exc:
            raise PermissionError("unknown virtual worker identity") from exc

    def worker_for_address(self, address):
        try:
            canonical = str(ipaddress.ip_address(address))
        except (ValueError, TypeError) as exc:
            raise PermissionError("invalid virtual worker address") from exc
        try:
            return self._workers_by_address[canonical]
        except KeyError as exc:
            raise PermissionError("virtual worker address is not registered") from exc

    def resolve(self, address, port):
        try:
            canonical = str(ipaddress.ip_address(address))
        except (ValueError, TypeError) as exc:
            raise PermissionError("invalid virtual worker address") from exc
        if canonical not in self._workers_by_address:
            raise PermissionError("virtual worker address is not registered")
        if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
            raise PermissionError("invalid virtual TCP port")
        service = self.port_services.get(port)
        if service is None:
            raise PermissionError("virtual TCP port is not allowlisted")
        return self._workers_by_address[canonical], service

    def snapshot(self):
        return {
            "network": str(self.network),
            "workers": dict(self._addresses),
            "ports": dict(self.port_services),
        }
