"""Event-driven recurrent multidimensional MatrixFlow reference fabric.

This is a clockless scheduler model: nodes update when an input event makes
them eligible, then notify downstream nodes only when their state changes
enough. It is not a transistor-level asynchronous circuit or a speed claim.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from itertools import product
import math
import torch


@dataclass
class HyperLatticeResult:
    state: torch.Tensor
    events: int
    node_updates: int
    changed_nodes: int
    queue_high_water: int
    converged: bool
    max_delta: float
    event_limit_reached: bool


class ClocklessHyperLattice:
    """Nonlinear recurrent graph embedded in an N-dimensional lattice."""

    def __init__(self, shape: tuple[int, ...], width: int = 8, seed: int = 17,
                 relaxation: float = 0.25, threshold: float = 1e-5,
                 cross_axis_links: bool = True):
        if len(shape) < 2 or any(int(n) < 2 for n in shape):
            raise ValueError("shape must contain at least two dimensions, each >= 2")
        if width < 1:
            raise ValueError("width must be positive")
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("relaxation must be in (0,1]")
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        self.shape = tuple(int(n) for n in shape)
        self.width = int(width)
        self.node_count = math.prod(self.shape)
        self.relaxation = float(relaxation)
        self.threshold = float(threshold)
        self._coords = list(product(*(range(n) for n in self.shape)))
        self._coord_to_id = {c: i for i, c in enumerate(self._coords)}
        self.outgoing: list[list[int]] = [[] for _ in range(self.node_count)]
        edge_pairs: list[tuple[int, int]] = []
        offsets = []
        for axis in range(len(self.shape)):
            for sign in (-1, 1):
                delta = [0] * len(self.shape)
                delta[axis] = sign
                offsets.append(tuple(delta))
        if cross_axis_links:
            for a in range(len(self.shape)):
                for b in range(a + 1, len(self.shape)):
                    for sa, sb in product((-1, 1), repeat=2):
                        delta = [0] * len(self.shape)
                        delta[a], delta[b] = sa, sb
                        offsets.append(tuple(delta))
        for src, coord in enumerate(self._coords):
            for delta in offsets:
                target = tuple(c + d for c, d in zip(coord, delta))
                if all(0 <= v < n for v, n in zip(target, self.shape)):
                    dst = self._coord_to_id[target]
                    if (src, dst) not in edge_pairs:
                        edge_pairs.append((src, dst))
                        self.outgoing[src].append(dst)
        self.edge_pairs = tuple(edge_pairs)
        incoming: list[list[int]] = [[] for _ in range(self.node_count)]
        for src, dst in self.edge_pairs:
            incoming[dst].append(src)
        self.incoming = incoming
        generator = torch.Generator(device="cpu").manual_seed(seed)
        degree_scale = 1.0 / math.sqrt(max(1, max(map(len, incoming))) * width)
        self.edge_weights: dict[tuple[int, int], torch.Tensor] = {}
        for src, dst in self.edge_pairs:
            self.edge_weights[(src, dst)] = (
                torch.randn(width, width, generator=generator) * degree_scale * 0.35
            )
        self.bias = torch.randn(self.node_count, width, generator=generator) * 0.02
        self.state = torch.zeros(self.node_count, width, dtype=torch.float32)
        self.drive = torch.zeros_like(self.state)

    def inject(self, node: int, value: torch.Tensor | list[float]) -> None:
        if not 0 <= node < self.node_count:
            raise ValueError("node index out of range")
        signal = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
        if signal.numel() != self.width:
            raise ValueError(f"signal must contain exactly {self.width} values")
        self.drive[node] += signal

    def run(self, seed_nodes: list[int] | tuple[int, ...] | None = None,
            max_events: int = 100_000) -> HyperLatticeResult:
        if max_events < 1:
            raise ValueError("max_events must be positive")
        seeds = list(range(self.node_count)) if seed_nodes is None else list(seed_nodes)
        if any(not 0 <= n < self.node_count for n in seeds):
            raise ValueError("seed node index out of range")
        queue = deque()
        queued = [False] * self.node_count

        def schedule(node: int) -> None:
            if not queued[node]:
                queued[node] = True
                queue.append(node)

        for node in seeds:
            schedule(node)
        high_water = len(queue)
        events = updates = changed = 0
        max_delta_seen = 0.0
        while queue and events < max_events:
            node = queue.popleft()
            queued[node] = False
            events += 1
            aggregate = self.drive[node] + self.bias[node]
            for src in self.incoming[node]:
                aggregate = aggregate + self.state[src] @ self.edge_weights[(src, node)]
            candidate = torch.tanh(aggregate)
            old = self.state[node].clone()
            self.state[node] = old + self.relaxation * (candidate - old)
            delta = float(torch.max(torch.abs(self.state[node] - old)))
            updates += 1
            max_delta_seen = max(max_delta_seen, delta)
            if delta > self.threshold:
                changed += 1
                for dst in self.outgoing[node]:
                    schedule(dst)
                high_water = max(high_water, len(queue))
        return HyperLatticeResult(
            state=self.state.reshape(*self.shape, self.width).clone(),
            events=events, node_updates=updates, changed_nodes=changed,
            queue_high_water=high_water, converged=(len(queue) == 0),
            max_delta=max_delta_seen, event_limit_reached=bool(queue))

    def topology_summary(self) -> dict[str, int]:
        cross = 0
        for src, dst in self.edge_pairs:
            a, b = self._coords[src], self._coords[dst]
            if sum(x != y for x, y in zip(a, b)) > 1:
                cross += 1
        return {"dimensions": len(self.shape), "nodes": self.node_count,
                "directed_edges": len(self.edge_pairs), "cross_axis_edges": cross,
                "nodes_with_feedback_path": self.node_count if self.edge_pairs else 0}
