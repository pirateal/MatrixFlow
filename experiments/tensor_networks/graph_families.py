"""Deterministic Boolean graph families for treewidth experiments."""
from __future__ import annotations


def make_pairwise_or_clique(width: int) -> dict:
    """Return a circuit whose output is AND over every pairwise input OR.

    Every input is explicitly copied into one branch per incident pair. The
    resulting primal graph contains a complete graph over the primary inputs,
    giving a controlled high-treewidth family. Output is one iff at most one
    primary input is zero, so the exact model count is width + 1.
    """
    if width < 3:
        raise ValueError("clique width must be at least three")
    inputs = [f"i{i}" for i in range(width)]
    gates = []
    serial = 0
    leaves_by_input = {}

    for input_name in inputs:
        leaves = [input_name]
        while len(leaves) < width - 1:
            source = leaves.pop(0)
            left, right = f"copy{serial}a", f"copy{serial}b"
            serial += 1
            gates.append({
                "op": "COPY",
                "inputs": [source],
                "outputs": [left, right],
            })
            leaves.extend((left, right))
        leaves_by_input[input_name] = leaves

    edge_outputs = []
    edge_serial = 0
    for i in range(width):
        for j in range(i + 1, width):
            left = leaves_by_input[inputs[i]].pop(0)
            right = leaves_by_input[inputs[j]].pop(0)
            output = f"pair{edge_serial}"
            edge_serial += 1
            gates.append({
                "op": "OR",
                "inputs": [left, right],
                "output": output,
            })
            edge_outputs.append(output)

    accumulator = edge_outputs[0]
    for index, wire in enumerate(edge_outputs[1:]):
        output = f"all{index}"
        gates.append({
            "op": "AND",
            "inputs": [accumulator, wire],
            "output": output,
        })
        accumulator = output

    return {
        "inputs": inputs,
        "outputs": [accumulator],
        "gates": gates,
    }
