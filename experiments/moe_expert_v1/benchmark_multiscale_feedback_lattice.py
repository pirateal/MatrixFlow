"""Small CPU benchmark for the multiscale recurrent feedback lattice."""
from __future__ import annotations

import argparse
import json
import statistics
import time
import torch

from multiscale_feedback_lattice import MultiscaleFeedbackLattice


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="4,4,4")
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-events", type=int, default=100000)
    p.add_argument("--output", default="")
    args = p.parse_args()
    shape = tuple(int(v) for v in args.shape.split(","))
    timings = []
    last = None
    topology = None
    for run_index in range(args.warmup + args.repeats):
        net = MultiscaleFeedbackLattice(shape, width=args.width, levels=args.levels)
        net.inject(0, tuple(0 for _ in shape), torch.ones(args.width))
        topology = net.topology_summary()
        start = time.perf_counter()
        result = net.run(seed_nodes=[net.node_ids[(0, tuple(0 for _ in shape))]],
                         max_events=args.max_events)
        elapsed = (time.perf_counter() - start) * 1000.0
        if run_index >= args.warmup:
            timings.append(elapsed)
        last = result
    report = {
        "shape": shape,
        "width": args.width,
        "requested_levels": args.levels,
        "topology": topology,
        "median_event_run_ms": statistics.median(timings),
        "timings_ms": timings,
        "events": last.events,
        "changed_nodes": last.changed_nodes,
        "queue_high_water": last.queue_high_water,
        "converged": last.converged,
        "event_limit_reached": last.event_limit_reached,
        "max_delta": last.max_delta,
        "state_bytes": topology["state_values"] * 4,
        "transform_bytes": topology["transform_parameters"] * 4,
        "note": "Python/PyTorch CPU reference; timing is not a hardware speedup claim.",
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(rendered + "\n")


if __name__ == "__main__":
    main()
