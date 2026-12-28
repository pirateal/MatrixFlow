#!/usr/bin/env python3
"""Direction-aware, bounded Slurm TCP port policy for MatrixFlow's overlay pilot."""


class SlurmPortPolicy:
    """Describe the minimum pilot port plan; this class authorizes, not forwards.

    The pilot has one controller (slurmctld + srun client) and N compute workers
    (slurmd + slurmstepd). Slurm requires bidirectional host connectivity, but
    the fixed daemon ports have distinct listener directions.
    """

    def __init__(self, controller_id, worker_ids,
                 slurmctld_port=6817, slurmd_port=6818,
                 srun_port_range=(6820, 6831)):
        self.controller_id = str(controller_id)
        self.worker_ids = tuple(str(item) for item in worker_ids)
        self.hosts = (self.controller_id,) + self.worker_ids
        if not self.controller_id or not self.worker_ids:
            raise ValueError("controller and at least one worker are required")
        if len(set(self.hosts)) != len(self.hosts):
            raise ValueError("controller and worker IDs must be unique")
        self.slurmctld_port = self._port(slurmctld_port)
        self.slurmd_port = self._port(slurmd_port)
        if self.slurmctld_port == self.slurmd_port:
            raise ValueError("slurmctld and slurmd ports must differ")
        if (not isinstance(srun_port_range, (tuple, list)) or
                len(srun_port_range) != 2):
            raise ValueError("srun_port_range must be (first, last)")
        self.srun_first = self._port(srun_port_range[0])
        self.srun_last = self._port(srun_port_range[1])
        if self.srun_first > self.srun_last:
            raise ValueError("srun port range is reversed")
        if self.srun_first <= self.slurmctld_port <= self.srun_last:
            raise ValueError("srun range overlaps slurmctld port")
        if self.srun_first <= self.slurmd_port <= self.srun_last:
            raise ValueError("srun range overlaps slurmd port")
        # One srun uses four listening ports for a small job; reserve 12
        # ports to permit a small amount of concurrent test activity.
        if self.srun_last - self.srun_first + 1 < 4:
            raise ValueError("SrunPortRange must contain at least four ports")

    @staticmethod
    def _port(value):
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 65535:
            raise ValueError("TCP port must be an integer in 1..65535")
        return value

    def authorize(self, source, destination, port):
        """Return True only for an explicitly described Slurm connection."""
        if source not in self.hosts or destination not in self.hosts or source == destination:
            return False
        if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
            return False

        # slurmctld listens on 6817; compute daemons initiate requests to it.
        if port == self.slurmctld_port:
            return source in self.worker_ids and destination == self.controller_id

        # slurmd listens on 6818; slurmctld and peer slurmds contact it.
        if port == self.slurmd_port:
            return destination in self.worker_ids and source in self.hosts

        # Job-step / I/O ports are restricted to this configured small range.
        # Slurm's network guide requires bidirectional IP connectivity among
        # cluster hosts and from hosts where srun is run.
        return self.srun_first <= port <= self.srun_last

    def rules(self):
        result = []
        for worker in self.worker_ids:
            result.append({"source": worker, "destination": self.controller_id,
                           "port": self.slurmctld_port, "purpose": "slurmctld"})
            result.append({"source": self.controller_id, "destination": worker,
                           "port": self.slurmd_port, "purpose": "slurmd"})
            for peer in self.worker_ids:
                if peer != worker:
                    result.append({"source": worker, "destination": peer,
                                   "port": self.slurmd_port, "purpose": "slurmd-fanout"})
        result.append({"source": "any-cluster-host", "destination": "any-other-cluster-host",
                       "port_range": [self.srun_first, self.srun_last],
                       "purpose": "srun-job-step-and-io"})
        return result

    def slurm_conf_fragment(self):
        return "\n".join((
            f"SlurmctldPort={self.slurmctld_port}",
            f"SlurmdPort={self.slurmd_port}",
            f"SrunPortRange={self.srun_first}-{self.srun_last}",
        )) + "\n"

    def snapshot(self):
        return {
            "controller": self.controller_id,
            "workers": list(self.worker_ids),
            "slurmctld_port": self.slurmctld_port,
            "slurmd_port": self.slurmd_port,
            "srun_port_range": [self.srun_first, self.srun_last],
            "srun_port_count": self.srun_last - self.srun_first + 1,
            "rules": self.rules(),
        }
