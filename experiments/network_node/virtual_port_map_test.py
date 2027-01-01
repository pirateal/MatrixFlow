#!/usr/bin/env python3
"""Policy tests for stable MatrixFlow virtual worker addresses."""
from virtual_port_map import VirtualPortRegistry


def main():
    registry = VirtualPortRegistry(
        ["worker-01", "worker-02", "worker-03", "worker-04"],
        port_services={19391: "echo"}
    )
    assert registry.address_for("worker-01") == "10.254.0.1"
    assert registry.address_for("worker-02") == "10.254.0.2"
    assert registry.address_for("worker-03") == "10.254.0.3"
    assert registry.address_for("worker-04") == "10.254.0.4"
    assert registry.resolve("10.254.0.2", 19391) == ("worker-02", "echo")
    assert registry.resolve("10.254.0.4", 19391) == ("worker-04", "echo")

    for address, port in [
        ("10.254.0.99", 19391),
        ("10.254.0.2", 22),
        ("10.254.0.2", 0),
        ("not-an-ip", 19391),
    ]:
        try:
            registry.resolve(address, port)
        except PermissionError:
            pass
        else:
            raise AssertionError("unauthorized virtual route accepted: %r:%r" % (address, port))

    try:
        registry.address_for("worker-unknown")
    except PermissionError:
        pass
    else:
        raise AssertionError("unknown worker identity accepted")

    # Reordering the configured worker list is an explicit address-plan change.
    reordered = VirtualPortRegistry(["worker-02", "worker-01", "worker-03", "worker-04"])
    assert reordered.address_for("worker-02") == "10.254.0.1"

    shared_addresses = {
        "worker-01": "10.239.0.11",
        "worker-02": "10.239.0.12",
        "worker-03": "10.239.0.13",
        "worker-04": "10.239.0.14",
    }
    shared = VirtualPortRegistry(
        list(shared_addresses), network="10.239.0.0/24",
        port_services={24000: "overlay"}, addresses=shared_addresses,
    )
    assert shared.address_for("worker-03") == "10.239.0.13"
    assert shared.worker_for_address("10.239.0.14") == "worker-04"
    assert shared.resolve("10.239.0.11", 24000) == ("worker-01", "overlay")
    for invalid in (
        {"worker-01": "10.239.0.11", "worker-02": "10.239.0.12",
         "worker-03": "10.239.0.13"},
        {"worker-01": "10.239.0.11", "worker-02": "10.239.0.11",
         "worker-03": "10.239.0.13", "worker-04": "10.239.0.14"},
        {"worker-01": "10.240.0.11", "worker-02": "10.239.0.12",
         "worker-03": "10.239.0.13", "worker-04": "10.239.0.14"},
    ):
        try:
            VirtualPortRegistry(
                list(shared_addresses), network="10.239.0.0/24",
                addresses=invalid,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("invalid explicit address map accepted")

    print("FOUR_WORKER_VIRTUAL_PORT_REGISTRY_POLICY_PASS", registry.snapshot())


if __name__ == "__main__":
    main()
