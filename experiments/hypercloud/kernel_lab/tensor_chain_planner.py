#!/usr/bin/env python3
"""Exact dynamic-programming planner for a dense matrix/tensor chain."""
import argparse
import json


def optimal_plan(dimensions):
    dims = tuple(int(x) for x in dimensions)
    if len(dims) < 3 or len(dims) > 65 or any(x <= 0 for x in dims):
        raise ValueError("provide 3..65 positive chain dimensions")
    n = len(dims) - 1
    cost = [[0] * n for _ in range(n)]
    split = [[None] * n for _ in range(n)]
    for width in range(2, n + 1):
        for i in range(n - width + 1):
            j = i + width - 1
            best = None
            for k in range(i, j):
                candidate = (
                    cost[i][k] + cost[k + 1][j]
                    + dims[i] * dims[k + 1] * dims[j + 1]
                )
                if best is None or candidate < best:
                    best = candidate
                    split[i][j] = k
            cost[i][j] = best

    def render(i, j):
        if i == j:
            return f"T{i}"
        k = split[i][j]
        return f"({render(i, k)}*{render(k + 1, j)})"

    return {
        "matrix_count": n,
        "dimensions": list(dims),
        "minimum_multiply_accumulate_cost": cost[0][n - 1],
        "minimum_flops_estimate": 2 * cost[0][n - 1],
        "parenthesization": render(0, n - 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dimensions", nargs="+", type=int)
    args = parser.parse_args()
    print(json.dumps({"schema": "matrixflow-tensor-chain-plan-v1",
                      **optimal_plan(args.dimensions)}, sort_keys=True))


if __name__ == "__main__":
    main()
