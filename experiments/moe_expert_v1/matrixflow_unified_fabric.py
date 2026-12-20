"""Unified MatrixFlow recurrent compute fabric.

Combines multiscale topology, event-triggered scheduling, shared relation
transforms, low-rank expert residuals, optional signed-INT4 shared weights,
and a separate exact GF(16) symbol-domain path.

GF(16) is not FP4 floating point or signed INT4. Reversible nibble transforms
are used for exact symbol-state snapshots. This is a CPU reference model, not
a physical clockless circuit or a speed claim.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
import math
from typing import Any

import torch

try:
    from matrixflow_int4 import pack_signed_int4, packed_int4_linear
    from fp4_gf16_lattice import gf16_matvec_streaming, apply_symbol_lut
    from fp4_reversible_lattice import transform_lattice, inverse_lattice, pack_nibbles, unpack_nibbles
except ImportError:
    from .matrixflow_int4 import pack_signed_int4, packed_int4_linear
    from .fp4_gf16_lattice import gf16_matvec_streaming, apply_symbol_lut
    from .fp4_reversible_lattice import transform_lattice, inverse_lattice, pack_nibbles, unpack_nibbles


@dataclass
class UnifiedRunResult:
    states: tuple[torch.Tensor, ...]
    events: int
    node_updates: int
    changed_nodes: int
    queue_high_water: int
    converged: bool
    event_limit_reached: bool
    max_delta: float
    expert_uses: tuple[int, ...]
    schedule: str


class MatrixFlowUnifiedFabric:
    """Multiscale recurrent fabric with numeric and finite-field paths.

    arithmetic:
      float32 - numeric recurrent neural computation.
      int4    - numeric path with packed signed-INT4 shared relation matrices.
      gf16    - exact finite-field symbol computation and LUT activation.
    """

    RELATIONS = ("lateral", "fine_to_coarse", "coarse_to_fine", "self")

    def __init__(
        self, shape: tuple[int, ...], width: int = 8, levels: int = 3,
        arithmetic: str = "float32", experts: int = 4, top_k: int = 2,
        rank: int = 2, seed: int = 41, relaxation: float = 0.2,
        threshold: float = 1e-5, diagonal_links: bool = True,
        symbol_lut: torch.Tensor | None = None,
    ):
        if len(shape) < 2 or any(int(n) < 2 for n in shape):
            raise ValueError("shape must have at least two dimensions, each >= 2")
        if width < 2 or levels < 1 or experts < 1:
            raise ValueError("width >= 2, levels >= 1 and experts >= 1 are required")
        if arithmetic not in ("float32", "int4", "gf16"):
            raise ValueError("arithmetic must be float32, int4 or gf16")
        if arithmetic == "int4" and width % 2:
            raise ValueError("signed INT4 requires an even feature width")
        if not 1 <= top_k <= experts:
            raise ValueError("top_k must be in [1, experts]")
        if not 1 <= rank <= width:
            raise ValueError("rank must be in [1, width]")
        if not 0.0 < relaxation <= 1.0 or threshold < 0:
            raise ValueError("relaxation must be in (0,1] and threshold non-negative")

        self.base_shape = tuple(int(n) for n in shape)
        self.width, self.arithmetic = int(width), arithmetic
        self.experts, self.top_k, self.rank = int(experts), int(top_k), int(rank)
        self.relaxation, self.threshold = float(relaxation), float(threshold)

        # Pyramid includes the single-node root whenever levels request it.
        self.level_shapes = [self.base_shape]
        for _ in range(1, levels):
            prev = self.level_shapes[-1]
            nxt = tuple((n + 1) // 2 for n in prev)
            if nxt == prev:
                break
            self.level_shapes.append(nxt)

        self.nodes = []
        self.node_ids = {}
        for level, level_shape in enumerate(self.level_shapes):
            for coord in product(*(range(n) for n in level_shape)):
                self.node_ids[(level, coord)] = len(self.nodes)
                self.nodes.append((level, coord))
        self.node_count = len(self.nodes)

        self.incoming = [[] for _ in self.nodes]
        self.outgoing = [[] for _ in self.nodes]
        edges = set()
        offsets = []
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

        # Same-scale lateral and diagonal cross-dimensional links.
        for level, level_shape in enumerate(self.level_shapes):
            for coord in product(*(range(n) for n in level_shape)):
                src = self.node_ids[(level, coord)]
                for delta in offsets:
                    target_coord = tuple(c + d for c, d in zip(coord, delta))
                    if all(0 <= v < n for v, n in zip(target_coord, level_shape)):
                        edges.add((src, self.node_ids[(level, target_coord)], 0))

        # Bidirectional links between each fine cell and its coarse parent.
        for level in range(len(self.level_shapes) - 1):
            for coord in product(*(range(n) for n in self.level_shapes[level])):
                parent = tuple(v // 2 for v in coord)
                fine_id = self.node_ids[(level, coord)]
                coarse_id = self.node_ids[(level + 1, parent)]
                edges.add((fine_id, coarse_id, 1))
                edges.add((coarse_id, fine_id, 2))

        for src, dst, relation in sorted(edges):
            self.outgoing[src].append(dst)
            self.incoming[dst].append((src, relation))
        self.edge_count = len(edges)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        max_degree = max(1, max(len(v) for v in self.incoming))
        scale = 0.24 / math.sqrt(max_degree * width)
        self.expert_uses = [0] * experts

        if arithmetic in ("float32", "int4"):
            shared = torch.randn(4, width, width, generator=gen) * scale
            self.gate_transforms = torch.randn(4, width, width, generator=gen) * (0.08 / math.sqrt(width))
            self.expert_left = torch.randn(experts, 4, width, rank, generator=gen) * (0.06 / math.sqrt(width))
            self.expert_right = torch.randn(experts, 4, rank, width, generator=gen) * (0.06 / math.sqrt(width))
            self.router = torch.randn(width, experts, generator=gen) * (0.1 / math.sqrt(width))
            self.expert_bias = torch.randn(experts, 4, width, generator=gen) * 0.002
            self.bias = torch.randn(self.node_count, width, generator=gen) * 0.005
            self.drive = torch.zeros(self.node_count, width, dtype=torch.float32)
            self.state = torch.zeros_like(self.drive)
            self.shared_transforms = shared
            self.packed_shared = None
            if arithmetic == "int4":
                self.packed_shared = [pack_signed_int4(shared[r], group_size=width) for r in range(4)]
                self.shared_transforms = None  # no duplicate full-precision copy
            self.symbol_transforms = None
            self.symbol_lut = None
        else:
            self.symbol_transforms = torch.randint(
                0, 16, (experts, 4, width, width), generator=gen, dtype=torch.uint8
            )
            self.symbol_lut = (
                symbol_lut.to(dtype=torch.uint8).clone() if symbol_lut is not None
                else ((torch.arange(16, dtype=torch.int64) * 5 + 3) & 0xF).to(torch.uint8)
            )
            if self.symbol_lut.ndim != 1 or self.symbol_lut.numel() != 16:
                raise ValueError("symbol_lut must contain exactly 16 entries")
            if int(self.symbol_lut.min()) < 0 or int(self.symbol_lut.max()) > 15:
                raise ValueError("symbol_lut values must lie in 0..15")
            self.bias = torch.randint(0, 16, (self.node_count, width), generator=gen, dtype=torch.uint8)
            self.drive = torch.zeros(self.node_count, width, dtype=torch.uint8)
            self.state = torch.zeros_like(self.drive)
            self.shared_transforms = self.packed_shared = None
            self.gate_transforms = self.expert_left = self.expert_right = None
            self.router = self.expert_bias = None

    def inject(self, level: int, coord: tuple[int, ...], value: Any) -> None:
        key = (int(level), tuple(int(v) for v in coord))
        if key not in self.node_ids:
            raise ValueError("unknown lattice coordinate")
        dtype = torch.uint8 if self.arithmetic == "gf16" else torch.float32
        signal = torch.as_tensor(value, dtype=dtype).reshape(-1)
        if signal.numel() != self.width:
            raise ValueError(f"signal must contain exactly {self.width} values")
        if self.arithmetic == "gf16":
            if signal.numel() and (int(signal.min()) < 0 or int(signal.max()) > 15):
                raise ValueError("GF(16) symbols must lie in 0..15")
            self.drive[self.node_ids[key]] ^= signal
        else:
            self.drive[self.node_ids[key]] += signal

    def _route_numeric(self, old: torch.Tensor):
        values, indices = torch.topk(old @ self.router, self.top_k)
        return indices, torch.softmax(values, dim=0)

    def _shared_projection(self, source: torch.Tensor, relation: int) -> torch.Tensor:
        if self.packed_shared is not None:
            return packed_int4_linear(source, self.packed_shared[relation])
        return source @ self.shared_transforms[relation].transpose(0, 1)

    def _numeric_message(self, source, relation, expert_ids, route_weights):
        message = self._shared_projection(source, relation)
        for expert, route_weight in zip(expert_ids.tolist(), route_weights):
            latent = source @ self.expert_right[expert, relation].transpose(0, 1)
            correction = latent @ self.expert_left[expert, relation].transpose(0, 1)
            message = message + route_weight * (correction + self.expert_bias[expert, relation])
        return message

    def _numeric_update(self, node: int, states: torch.Tensor):
        old = states[node]
        expert_ids, route_weights = self._route_numeric(old)
        aggregate = self.drive[node] + self.bias[node]
        gate_input = old @ self.gate_transforms[3].transpose(0, 1)
        for src, relation in self.incoming[node]:
            source = states[src]
            aggregate = aggregate + self._numeric_message(source, relation, expert_ids, route_weights)
            gate_input = gate_input + source @ self.gate_transforms[relation].transpose(0, 1)
        candidate = torch.tanh(aggregate)
        gate = torch.sigmoid(gate_input)
        target = gate * candidate + (1.0 - gate) * old
        return old + self.relaxation * (target - old), expert_ids.tolist()

    def _route_symbol(self, old: torch.Tensor) -> int:
        code = 0
        for value in old.tolist():
            code ^= int(value)
        return code % self.experts

    def _symbol_projection(self, source, relation, expert):
        return gf16_matvec_streaming(
            self.symbol_transforms[expert, relation], source.to(torch.uint8).reshape(1, self.width)
        )[0]

    def _symbol_update(self, node: int, states: torch.Tensor):
        old = states[node]
        expert = self._route_symbol(old)
        aggregate = self.drive[node] ^ self.bias[node]
        aggregate ^= self._symbol_projection(old, 3, expert)  # explicit recurrent self-link
        for src, relation in self.incoming[node]:
            aggregate ^= self._symbol_projection(states[src], relation, expert)
        return apply_symbol_lut(aggregate, self.symbol_lut), [expert]

    def _update(self, node: int, states: torch.Tensor):
        if self.arithmetic == "gf16":
            return self._symbol_update(node, states)
        return self._numeric_update(node, states)

    def _level_tensors(self, flat: torch.Tensor):
        levels = []
        for level, shp in enumerate(self.level_shapes):
            tensor = torch.empty(*shp, self.width, dtype=flat.dtype)
            for coord in product(*(range(n) for n in shp)):
                tensor[coord] = flat[self.node_ids[(level, coord)]]
            levels.append(tensor)
        return tuple(levels)

    def run(self, seed_nodes: list[int] | None = None, max_events: int = 200_000):
        if max_events < 1:
            raise ValueError("max_events must be positive")
        seeds = list(range(self.node_count)) if seed_nodes is None else list(seed_nodes)
        if any(n < 0 or n >= self.node_count for n in seeds):
            raise ValueError("seed node index out of range")
        queue, queued = deque(), [False] * self.node_count

        def schedule(node):
            if not queued[node]:
                queued[node] = True
                queue.append(node)

        for node in seeds:
            schedule(node)
        high_water = len(queue)
        events = updates = changed = 0
        max_delta = 0.0
        self.expert_uses = [0] * self.experts

        while queue and events < max_events:
            node = queue.popleft()
            queued[node] = False
            events += 1
            updated, selected = self._update(node, self.state)
            old = self.state[node].clone()
            if self.arithmetic == "gf16":
                delta = float((updated != old).sum())
                node_changed = bool(torch.any(updated != old))
            else:
                delta = float(torch.max(torch.abs(updated - old)))
                node_changed = delta > self.threshold
            self.state[node] = updated
            updates += 1
            max_delta = max(max_delta, delta)
            for expert in selected:
                self.expert_uses[expert] += 1
            if node_changed:
                changed += 1
                for dst in self.outgoing[node]:
                    schedule(dst)
                high_water = max(high_water, len(queue))

        pending = bool(queue)
        return UnifiedRunResult(
            self._level_tensors(self.state), events, updates, changed, high_water,
            not pending, pending, max_delta, tuple(self.expert_uses), "event"
        )

    def run_synchronous(self, max_sweeps: int = 1000):
        """Full-node Jacobi sweeps; reference baseline for schedule comparisons."""
        if max_sweeps < 1:
            raise ValueError("max_sweeps must be positive")
        sweeps = updates = changed = 0
        max_delta = 0.0
        self.expert_uses = [0] * self.experts
        converged = False
        for _ in range(max_sweeps):
            previous = self.state.clone()
            next_state = previous.clone()
            sweep_delta = 0.0
            sweep_changed = 0
            for node in range(self.node_count):
                updated, selected = self._update(node, previous)
                if self.arithmetic == "gf16":
                    delta = float((updated != previous[node]).sum())
                    did_change = bool(torch.any(updated != previous[node]))
                else:
                    delta = float(torch.max(torch.abs(updated - previous[node])))
                    did_change = delta > self.threshold
                next_state[node] = updated
                sweep_delta = max(sweep_delta, delta)
                sweep_changed += int(did_change)
                for expert in selected:
                    self.expert_uses[expert] += 1
            self.state = next_state
            sweeps += 1
            updates += self.node_count
            changed += sweep_changed
            max_delta = max(max_delta, sweep_delta)
            settled = sweep_changed == 0 if self.arithmetic == "gf16" else sweep_delta <= self.threshold
            if settled:
                converged = True
                break
        return UnifiedRunResult(
            self._level_tensors(self.state), sweeps, updates, changed, self.node_count,
            converged, not converged, max_delta, tuple(self.expert_uses), "synchronous"
        )

    def topology_summary(self):
        relation_counts = [0, 0, 0]
        for edges in self.incoming:
            for _, relation in edges:
                relation_counts[relation] += 1
        if self.arithmetic == "gf16":
            transform_bytes = self.symbol_transforms.numel() * self.symbol_transforms.element_size()
            parameter_count = self.symbol_transforms.numel()
        else:
            gate_bytes = self.gate_transforms.numel() * self.gate_transforms.element_size()
            expert_bytes = (
                self.expert_left.numel() * self.expert_left.element_size()
                + self.expert_right.numel() * self.expert_right.element_size()
                + self.expert_bias.numel() * self.expert_bias.element_size()
                + self.router.numel() * self.router.element_size()
            )
            if self.packed_shared is not None:
                shared_bytes = sum(w.storage_nbytes for w in self.packed_shared)
                shared_count = sum(w.packed.numel() + w.scales.numel() for w in self.packed_shared)
            else:
                shared_bytes = self.shared_transforms.numel() * self.shared_transforms.element_size()
                shared_count = self.shared_transforms.numel()
            transform_bytes = gate_bytes + expert_bytes + shared_bytes
            parameter_count = shared_count + self.gate_transforms.numel() + self.expert_left.numel() + self.expert_right.numel() + self.expert_bias.numel() + self.router.numel()
        return {
            "dimensions": len(self.base_shape), "level_shapes": self.level_shapes,
            "nodes": self.node_count, "directed_edges": self.edge_count,
            "lateral_edges": relation_counts[0],
            "fine_to_coarse_edges": relation_counts[1],
            "coarse_to_fine_edges": relation_counts[2],
            "relations": list(self.RELATIONS), "arithmetic": self.arithmetic,
            "experts": self.experts, "top_k": 1 if self.arithmetic == "gf16" else self.top_k,
            "rank": 0 if self.arithmetic == "gf16" else self.rank,
            "state_values": self.state.numel(),
            "state_bytes": self.state.numel() * self.state.element_size(),
            "transform_bytes": transform_bytes, "parameter_count": parameter_count,
        }

    def packed_symbol_snapshot(self):
        """Losslessly transform and nibble-pack each GF(16) state level."""
        if self.arithmetic != "gf16":
            raise ValueError("reversible nibble snapshots require GF(16) state")
        snapshots = []
        axes = tuple(range(len(self.base_shape)))
        for tensor in self._level_tensors(self.state):
            encoded = transform_lattice(tensor, axes=axes)
            snapshots.append({"shape": tuple(tensor.shape), "count": tensor.numel(),
                              "packed": pack_nibbles(encoded)})
        return snapshots

    def restore_symbol_snapshot(self, snapshots):
        """Restore an exact symbol state from its reversible packed snapshot."""
        if self.arithmetic != "gf16":
            raise ValueError("symbol snapshots can be restored only into GF(16) fabric")
        if len(snapshots) != len(self.level_shapes):
            raise ValueError("snapshot level count mismatch")
        axes = tuple(range(len(self.base_shape)))
        for level, snapshot in enumerate(snapshots):
            expected = (*self.level_shapes[level], self.width)
            if tuple(snapshot["shape"]) != expected:
                raise ValueError("snapshot geometry mismatch")
            unpacked = unpack_nibbles(snapshot["packed"], int(snapshot["count"]))
            decoded = inverse_lattice(unpacked.reshape(expected), axes=axes)
            for coord in product(*(range(n) for n in self.level_shapes[level])):
                self.state[self.node_ids[(level, coord)]] = decoded[coord]
