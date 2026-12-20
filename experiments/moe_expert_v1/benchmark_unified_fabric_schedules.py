"""Compare event-driven and synchronous MatrixFlow unified-fabric schedules.

Both runs start from identical seeded weights and injected signals. This
reports work counters, final-state difference and wall time; it does not
assume that fewer scheduled updates automatically means faster execution.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
import statistics
import time
import torch

from matrixflow_unified_fabric import MatrixFlowUnifiedFabric


def build(args):
    shape = tuple(int(v) for v in args.shape.split(","))
    net = MatrixFlowUnifiedFabric(
        shape, width=args.width, levels=args.levels, arithmetic=args.arithmetic,
        experts=args.experts, top_k=args.top_k, rank=args.rank,
        seed=args.seed, threshold=args.threshold, tile_in=args.tile_in,
        cell_selector=args.cell_selector, active_fraction=args.active_fraction,
        sketch_dim=args.sketch_dim,
        sketch_residual_correction=args.sketch_residual_correction,
        nonlinear_cell_gates=args.nonlinear_cell_gates,
    )
    coord = tuple(n // 2 for n in shape)
    if args.arithmetic == "int4":
        signal = torch.linspace(-0.8, 0.8, args.width)
    else:
        signal = torch.linspace(-0.8, 0.8, args.width)
    net.inject(0, coord, signal)
    return net


def flatten_states(result):
    return torch.cat([level.reshape(-1).to(torch.float32) for level in result.states])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="4,4,4")
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--arithmetic", choices=("float32", "int4"), default="float32")
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--tile-in", type=int, default=2)
    p.add_argument("--cell-selector", choices=("all", "weight", "column_energy", "interaction"), default="all")
    p.add_argument("--active-fraction", type=float, default=1.0)
    p.add_argument("--sketch-dim", type=int, default=4)
    p.add_argument("--no-sketch-residual-correction", dest="sketch_residual_correction", action="store_false")
    p.set_defaults(sketch_residual_correction=True)
    p.add_argument("--nonlinear-cell-gates", dest="nonlinear_cell_gates", action="store_true")
    p.set_defaults(nonlinear_cell_gates=False)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--threshold", type=float, default=1e-4)
    p.add_argument("--max-events", type=int, default=100000)
    p.add_argument("--max-sweeps", type=int, default=1000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", default="")
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    event_net = build(args)
    sync_net = build(args)
    topology = event_net.topology_summary()

    start = time.perf_counter()
    event_result = event_net.run(max_events=args.max_events)
    event_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    sync_result = sync_net.run_synchronous(max_sweeps=args.max_sweeps)
    sync_ms = (time.perf_counter() - start) * 1000.0

    full_cell_reference = None
    reference_result = None
    if args.cell_selector != "all" and args.active_fraction < 1.0:
        reference_args = copy(args)
        reference_args.cell_selector = "all"
        reference_args.active_fraction = 1.0
        reference_net = build(reference_args)
        start = time.perf_counter()
        reference_result = reference_net.run(max_events=args.max_events)
        reference_ms = (time.perf_counter() - start) * 1000.0
        reference_state = flatten_states(reference_result)
        active_state = flatten_states(event_result)
        reference_delta = active_state - reference_state
        reference_norm = torch.linalg.vector_norm(reference_state).clamp_min(1e-12)
        full_cell_reference = {
            "node_updates": reference_result.node_updates,
            "converged": reference_result.converged,
            "elapsed_ms": reference_ms,
            "active_event_vs_full_cell_relative_l2_error": float(
                torch.linalg.vector_norm(reference_delta) / reference_norm
            ),
            "active_event_vs_full_cell_max_abs_error": float(reference_delta.abs().max()),
            "exact_message_macs": reference_result.exact_message_macs,
            "sketch_message_macs": reference_result.sketch_message_macs,
            "selector_score_macs": reference_result.selector_score_macs,
            "cell_gate_evaluations": reference_result.cell_gate_evaluations,
            "controller_macs": reference_result.controller_macs,
        }

    event_state = flatten_states(event_result)
    sync_state = flatten_states(sync_result)
    difference = event_state - sync_state
    denominator = torch.linalg.vector_norm(sync_state).clamp_min(1e-12)
    event_cell_total = event_result.cells_executed + event_result.cells_skipped
    sync_cell_total = sync_result.cells_executed + sync_result.cells_skipped
    report = {
        "topology": topology,
        "event": {
            "node_updates": event_result.node_updates,
            "changed_nodes": event_result.changed_nodes,
            "events": event_result.events,
            "queue_high_water": event_result.queue_high_water,
            "converged": event_result.converged,
            "elapsed_ms": event_ms,
            "expert_uses": event_result.expert_uses,
            "cells_executed": event_result.cells_executed,
            "cells_skipped": event_result.cells_skipped,
            "exact_message_macs": event_result.exact_message_macs,
            "sketch_message_macs": event_result.sketch_message_macs,
            "selector_score_macs": event_result.selector_score_macs,
            "cell_gate_evaluations": event_result.cell_gate_evaluations,
            "estimated_total_message_macs": event_result.exact_message_macs + event_result.sketch_message_macs,
            "controller_macs": event_result.controller_macs,
            "estimated_total_numeric_macs": event_result.exact_message_macs + event_result.sketch_message_macs + event_result.selector_score_macs + event_result.controller_macs,
            "edge_messages_processed": event_result.edge_messages_processed,
            "state_payload_bytes_read": event_result.state_payload_bytes_read,
            "state_payload_bytes_written": event_result.state_payload_bytes_written,
        },
        "synchronous": {
            "node_updates": sync_result.node_updates,
            "sweeps": sync_result.events,
            "changed_nodes": sync_result.changed_nodes,
            "converged": sync_result.converged,
            "elapsed_ms": sync_ms,
            "expert_uses": sync_result.expert_uses,
            "cells_executed": sync_result.cells_executed,
            "cells_skipped": sync_result.cells_skipped,
            "exact_message_macs": sync_result.exact_message_macs,
            "sketch_message_macs": sync_result.sketch_message_macs,
            "selector_score_macs": sync_result.selector_score_macs,
            "cell_gate_evaluations": sync_result.cell_gate_evaluations,
            "estimated_total_message_macs": sync_result.exact_message_macs + sync_result.sketch_message_macs,
            "controller_macs": sync_result.controller_macs,
            "estimated_total_numeric_macs": sync_result.exact_message_macs + sync_result.sketch_message_macs + sync_result.selector_score_macs + sync_result.controller_macs,
            "edge_messages_processed": sync_result.edge_messages_processed,
            "state_payload_bytes_read": sync_result.state_payload_bytes_read,
            "state_payload_bytes_written": sync_result.state_payload_bytes_written,
        },
        "full_cell_reference": full_cell_reference,
        "comparison": {
            "event_to_synchronous_update_ratio": (
                event_result.node_updates / max(sync_result.node_updates, 1)
            ),
            "final_state_max_abs_difference": float(difference.abs().max()),
            "final_state_relative_l2_difference": float(
                torch.linalg.vector_norm(difference) / denominator
            ),
            "event_to_synchronous_wall_time_ratio": event_ms / max(sync_ms, 1e-12),
            "event_cell_execution_fraction": event_result.cells_executed / max(event_cell_total, 1),
            "synchronous_cell_execution_fraction": sync_result.cells_executed / max(sync_cell_total, 1),
            "event_to_full_cell_message_mac_ratio": (
                (event_result.exact_message_macs + event_result.sketch_message_macs)
                / max(reference_result.exact_message_macs, 1)
                if reference_result is not None else None
            ),
            "synchronous_to_full_cell_message_mac_ratio": (
                (sync_result.exact_message_macs + sync_result.sketch_message_macs)
                / max(reference_result.exact_message_macs, 1)
                if reference_result is not None else None
            ),
            "event_to_full_cell_numeric_mac_ratio": (
                (event_result.exact_message_macs + event_result.sketch_message_macs + event_result.selector_score_macs + event_result.controller_macs)
                / max(reference_result.exact_message_macs + reference_result.controller_macs, 1)
                if reference_result is not None else None
            ),
            "synchronous_to_full_cell_numeric_mac_ratio": (
                (sync_result.exact_message_macs + sync_result.sketch_message_macs + sync_result.selector_score_macs + sync_result.controller_macs)
                / max(reference_result.exact_message_macs + reference_result.controller_macs, 1)
                if reference_result is not None else None
            ),
        },
        "warning": (
            "Python/PyTorch CPU reference. Async and Jacobi schedules can "
            "follow different numerical trajectories; inspect convergence "
            "and final-state error before interpreting work ratios."
        ),
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(rendered + "\n")


if __name__ == "__main__":
    main()
