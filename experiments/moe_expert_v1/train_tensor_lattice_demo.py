"""Train a nonlinear MatrixFlow cross-lattice layer on a tiny teacher task.

The teacher and student have the same 4D architecture but independent weights.
The student learns the teacher's input/output mapping using ordinary PyTorch
backpropagation on CPU. This validates trainability, not language-model quality.
"""
from __future__ import annotations
import argparse
import json
import torch
import torch.nn.functional as F

from matrixflow_neural_lattice import MatrixFlowCrossLatticeLayer


def run_demo(steps: int = 300, samples: int = 256, learning_rate: float = 0.02,
             threads: int = 2) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(20261220)
    teacher = MatrixFlowCrossLatticeLayer(
        32, 16, tile_in=8, tile_out=4, rank_in=3, rank_out=2,
        nonlinear_cells=True,
    )
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    torch.manual_seed(20261221)
    student = MatrixFlowCrossLatticeLayer(
        32, 16, tile_in=8, tile_out=4, rank_in=3, rank_out=2,
        nonlinear_cells=True,
    )
    x = torch.randn(samples, 32)
    with torch.no_grad():
        target = teacher(x)
        initial_mse = F.mse_loss(student(x), target).item()

    optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = student(x)
        loss = F.mse_loss(prediction, target)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_mse = F.mse_loss(student(x), target).item()
    return {
        "task": "student learns a nonlinear cross-lattice teacher",
        "device": "CPU",
        "steps": steps,
        "samples": samples,
        "learning_rate": learning_rate,
        "initial_mse": initial_mse,
        "final_mse": final_mse,
        "mse_reduction_factor": initial_mse / max(final_mse, 1e-12),
        "student_parameters": student.parameter_count,
        "trainable_layer": {
            "input_features": 32,
            "output_features": 16,
            "tile_in": 8,
            "tile_out": 4,
            "rank_in": 3,
            "rank_out": 2,
            "nonlinear_cells": True,
        },
        "interpretation": "A small same-architecture teacher/student test validates backpropagation and optimisation. It is not a language-model or generalisation benchmark.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1 or args.samples < 2 or args.threads < 1:
        parser.error("steps/threads must be positive and samples must be at least 2")
    report = run_demo(args.steps, args.samples, args.learning_rate, args.threads)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
