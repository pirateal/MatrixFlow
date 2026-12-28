#!/usr/bin/env python3
"""Tests for MatrixFlow's direction-aware bounded Slurm port policy."""
from slurm_port_policy import SlurmPortPolicy


def main():
    policy = SlurmPortPolicy(
        "controller", ["worker-01", "worker-02", "worker-03", "worker-04"],
        srun_port_range=(6820, 6831)
    )

    # Fixed daemon listener directions and Slurm fanout.
    assert policy.authorize("worker-01", "controller", 6817)
    assert policy.authorize("controller", "worker-01", 6818)
    assert policy.authorize("worker-01", "worker-02", 6818)
    assert not policy.authorize("controller", "worker-01", 6817)
    assert not policy.authorize("worker-01", "controller", 6818)

    # Bounded job-step/I/O range is permitted between distinct cluster hosts.
    for port in range(6820, 6832):
        assert policy.authorize("controller", "worker-04", port)
        assert policy.authorize("worker-04", "controller", port)
        assert policy.authorize("worker-01", "worker-03", port)
    assert not policy.authorize("controller", "worker-01", 6819)
    assert not policy.authorize("controller", "worker-01", 6816)
    assert not policy.authorize("controller", "worker-01", 6832)
    assert not policy.authorize("worker-01", "unknown-worker", 6818)
    assert not policy.authorize("worker-01", "worker-01", 6820)
    assert not policy.authorize("worker-01", "controller", True)

    config = policy.slurm_conf_fragment()
    assert "SlurmctldPort=6817" in config
    assert "SlurmdPort=6818" in config
    assert "SrunPortRange=6820-6831" in config

    for invalid in [(6817, 6818), (6820, 6822), (6820, 6818)]:
        try:
            SlurmPortPolicy("controller", ["worker-01"],
                            srun_port_range=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid srun range accepted: %r" % (invalid,))

    print("SLURM_PORT_POLICY_PASS", policy.snapshot())


if __name__ == "__main__":
    main()
