"""Multiscale recurrent MatrixFlow hyperlattice reference.

A CPU research model with N-D lateral links plus bidirectional fine/coarse
feedback. Event scheduling is asynchronous software simulation, not a physical
clockless circuit and not a performance claim.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
import math
import torch


@dataclass
class MultiscaleResult:
    states: tuple[torch.Tensor, ...]
    events: int
    changed_nodes: int
    queue_high_water: int
    converged: bool
    event_limit_reached: bool
    max_delta: float


class MultiscaleFeedbackLattice:
    """N-dimensional lattice pyramid with lateral and bidirectional feedback."""

    def __init__(
        self,
        shape: tuple[int, ...],
        width: int = 8,
        levels: int = 3,
        seed: int = 23,
        relaxation: float = 0.2,
        threshold: float = 1e-5,
        diagonal_links: bool = True,
    ):
        if len(shape) < 2 or any(int(n) < 2 for n in shape):
            raise ValueError("shape must have at least two dimensions, each >= 2")
        if width < 1 or levels < 1:
            raise ValueError("width and levels must be positive")
        if not 0.0 < relaxation <= 1.0 or threshold < 0:
            raise ValueError("invalid relaxation or threshold")
        self.base_shape = tuple(int(n) for n in shape)
        self.width = int(width)
        self.relaxation = float(relaxation)
        self.threshold = float(threshold)

        self.level_shapes = [self.base_shape]
        for _ in range(1, levels):
            prev = self.level_shapes[-1]
            nxt = tuple((n + 1) // 2 for n in prev)
            if nxt == prev or math.prod(nxt) == 1:
                break
            self.level_shapes.append(nxt)

        self.nodes: list[tuple[int, tuple[int, ...]]] = []
        self.node_ids: dict[tuple[int, tuple[int, ...]], int] = {}
        for level, shp in enumerate(self.level_shapes):
            for coord in product(*(range(n) for n in shp)):
                self.node_ids[(level, coord)] = len(self.nodes)
                self.nodes.append((level, coord))

        # Relations describe direction of information movement.
        self.relation_names = ("lateral", "fine_to_coarse", "coarse_to_fine")
        self.incoming: list[list[tuple[int, int]]] = [[] for _ in self.nodes]
        self.outgoing: list[list[int]] = [[] for _ in self.nodes]
        edge_set: set[tuple[int, int, int]] = set()

        offsets: list[tuple[int, ...]] = []
        ndim = len(self.base_shape)
        for axis in range(ndim):
            for sign in (-1, 1):
                delta = [0] * ndim
                delta[axis] = sign
                offsets.append(tuple(delta))
        if diagonal_links:
            for a in range(ndim):
                for b in range(a + 1, ndim):
                    for sa, sb in product((-1, 1), repeat=2):
                        delta = [0] * ndim
                        delta[a], delta[b] = sa, sb
                        offsets.append(tuple(delta))

        # Same-scale directed neighbour edges.
        for level, shp in enumerate(self.level_shapes):
            for coord in product(*(range(n) for n in shp)):
                src = self.node_ids[(level, coord)]
                for delta in offsets:
                    target = tuple(c + d for c, d in zip(coord, delta))
                    if all(0 <= v < n for v, n in zip(target, shp)):
                        dst = self.node_ids[(level, target)]
                        edge_set.add((src, dst, 0))

        # Fine nodes send to parent; coarse nodes send feedback to children.
        for level in range(len(self.level_shapes) - 1):
            fine_shape = self.level_shapes[level]
            for fine_coord in product(*(range(n) for n in fine_shape)):
                coarse_coord = tuple(v // 2 for v in fine_coord)
                fine_id = self.node_ids[(level, fine_coord)]
                coarse_id = self.node_ids[(level + 1, coarse_coord)]
                edge_set.add((fine_id, coarse_id, 1))
                edge_set.add((coarse_id, fine_id, 2))

        for src, dst, relation in sorted(edge_set):
            self.outgoing[src].append(dst)
            self.incoming[dst].append((src, relation))
        self.edge_count = len(edge_set)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale = 0.30 / math.sqrt(max(1, max(map(len, self.incoming))) * width)
        self.transforms = torch.randn(3, width, width, generator=gen) * scale
        self.gates = torch.randn(3, width, width, generator=gen) * (0.15 / math.sqrt(width))
        self.bias = torch.randn(len(self.nodes), width, generator=gen) * 0.01
        self.drive = torch.zeros(len(self.nodes), width, dtype=torch.float32)
        self.state = torch.zeros_like(self.drive)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    def inject(self, level: int, coord: tuple[int, ...], value) -> None:
        key = (int(level), tuple(int(v) for v in coord))
        if key not in self.node_ids:
            raise ValueError("unknown lattice coordinate")
        signal = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
        if signal.numel() != self.width:
            raise ValueError(f"value must contain {self.width} features")
        self.drive[self.node_ids[key]] += signal

    def run(self, seed_nodes: list[int] | None = None,
            max_events: int = 200_000) -> MultiscaleResult:
        if max_events < 1:
            raise ValueError("max_events must be positive")
        seeds = list(range(self.node_count)) if seed_nodes is None else list(seed_nodes)
        if any(n < 0 or n >= self.node_count for n in seeds):
            raise ValueError("seed node index out of range")
        queue = deque()
        queued = [False] * self.node_count

        def schedule(n: int) -> None:
            if not queued[n]:
                queued[n] = True
                queue.append(n)

        for n in seeds:
            schedule(n)
        high_water = len(queue)
        events = changed = 0
        max_delta = 0.0
        while queue and events < max_events:
            node = queue.popleft()
            queued[node] = False
            events += 1
            lateral = self.drive[node] + self.bias[node]
            up = torch.zeros(self.width)
            down = torch.zeros(self.width)
            gate_input = torch.zeros(self.width)
            for src, relation in self.incoming[node]:
                transformed = self.state[src] @ self.transforms[relation]
                if relation == 0:
                    lateral = lateral + transformed
                elif relation == 1:
                    up = up + transformed
                else:
                    down = down + transformed
                gate_input = gate_input + self.state[src] @ self.gates[relation]
            old = self.state[node].clone()
            candidate = torch.tanh(lateral + up + down)
            gate = torch.sigmoid(gate_input + old @ self.gates[0])
            target = gate * candidate + (1.0 - gate) * old
            self.state[node] = old + self.relaxation * (target - old)
            delta = float(torch.max(torch.abs(self.state[node] - old)))
            max_delta = max(max_delta, delta)
            if delta > self.threshold:
                changed += 1
                for dst in self.outgoing[node]:
                    schedule(dst)
                high_water = max(high_water, len(queue))

        states = []
        for level, shp in enumerate(self.level_shapes):
            tensor = torch.empty(*shp, self.width, dtype=torch.float32)
            for coord in product(*(range(n) for n in shp)):
                tensor[coord] = self.state[self.node_ids[(level, coord)]]
            states.append(tensor)
        pending = bool(queue)
        return MultiscaleResult(tuple(states), events, changed, high_water,
                                not pending, pending, max_delta)

    def topology_summary(self) -> dict:
        relation_counts = [0, 0, 0]
        for dst_edges in self.incoming:
            for _, relation in dst_edges:
                relation_counts[relation] += 1
        return {
            "dimensions": len(self.base_shape),
            "level_shapes": self.level_shapes,
            "nodes": self.node_count,
            "directed_edges": self.edge_count,
            "lateral_edges": relation_counts[0],
            "fine_to_coarse_edges": relation_counts[1],
            "coarse_to_fine_edges": relation_counts[2],
            "state_values": self.node_count * self.width,
            "transform_parameters": self.transforms.numel() + self.gates.numel(),
        }
