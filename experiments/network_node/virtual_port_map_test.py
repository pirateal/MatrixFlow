#!/usr/bin/env python3
"""Policy tests for stable MatrixFlow virtual worker addresses."""
from virtual_port_map import VirtualPortRegistry


def main():
    registry = VirtualPortRegistry(
        ["worker-01", "worker-02", "worker-03"],
        port_services={19391: "echo", 16817: "slurm-control"}
    )
    assert registry.address_for("worker-01") == "10.254.0.1"
    assert registry.address_for("worker-02") == "10.254.0.2"
    assert registry.address_for("worker-03") == "10.254.0.3"
    assert registry.resolve("10.254.0.2", 19391) == ("worker-02", "echo")
    assert registry.resolve("10.254.0.3", 16817) == ("worker-03", "slurm-control")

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
    reordered = VirtualPortRegistry(["worker-02", "worker-01", "worker-03"])
    assert reordered.address_for("worker-02") == "10.254.0.1"
    print("VIRTUAL_PORT_REGISTRY_POLICY_PASS", registry.snapshot())


if __name__ == "__main__":
    main()
