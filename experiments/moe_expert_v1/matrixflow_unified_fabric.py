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
import torch.nn.functional as F

try:
    from matrixflow_int4 import pack_signed_int4, unpack_group
    from fp4_gf16_lattice import gf16_matvec_streaming, apply_symbol_lut
    from fp4_reversible_lattice import transform_lattice, inverse_lattice, pack_nibbles, unpack_nibbles
except ImportError:
    from .matrixflow_int4 import pack_signed_int4, unpack_group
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
    cells_executed: int
    cells_skipped: int
    exact_message_macs: int
    sketch_message_macs: int
    selector_score_macs: int
    cell_gate_evaluations: int
    edge_messages_processed: int
    state_payload_bytes_read: int
    state_payload_bytes_written: int
    controller_macs: int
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
        symbol_lut: torch.Tensor | None = None, tile_in: int = 2,
        cell_selector: str = "all", active_fraction: float = 1.0,
        sketch_dim: int = 4, sketch_residual_correction: bool = True,
        nonlinear_cell_gates: bool = False,
    ):
        if len(shape) < 2 or any(int(n) < 2 for n in shape):
            raise ValueError("shape must have at least two dimensions, each >= 2")
        if width < 2 or levels < 1 or experts < 1:
            raise ValueError("width >= 2, levels >= 1 and experts >= 1 are required")
        if arithmetic not in ("float32", "int4", "gf16"):
            raise ValueError("arithmetic must be float32, int4 or gf16")
        if arithmetic == "gf16" and experts > 16:
            raise ValueError("GF(16) symbol routing supports at most 16 experts")
        if arithmetic == "int4" and width % 2:
            raise ValueError("signed INT4 requires an even feature width")
        if tile_in < 1 or width % tile_in:
            raise ValueError("tile_in must be a positive divisor of width")
        if arithmetic == "int4" and tile_in % 2:
            raise ValueError("INT4 tile_in must be even")
        if cell_selector not in ("all", "weight", "column_energy", "interaction"):
            raise ValueError("cell_selector must be all, weight, column_energy or interaction")
        if arithmetic == "gf16" and cell_selector != "all":
            raise ValueError("adaptive numeric cell selectors are not applied to GF(16)")
        if not 0.0 < active_fraction <= 1.0 or sketch_dim < 1:
            raise ValueError("active_fraction must be in (0,1] and sketch_dim positive")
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
        self.tile_in, self.cell_count = int(tile_in), width // int(tile_in)
        self.cell_selector, self.active_fraction = cell_selector, float(active_fraction)
        self.sketch_dim = min(int(sketch_dim), width)
        self.sketch_residual_correction = bool(sketch_residual_correction) and arithmetic != "gf16"
        self.nonlinear_cell_gates = bool(nonlinear_cell_gates) and arithmetic != "gf16"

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
            self.cell_gate_slope = torch.ones(experts, 4, self.cell_count, rank)
            self.cell_gate_bias = torch.zeros(experts, 4, self.cell_count, rank)
            self.bias = torch.randn(self.node_count, width, generator=gen) * 0.005
            self.drive = torch.zeros(self.node_count, width, dtype=torch.float32)
            self.state = torch.zeros_like(self.drive)
            self.shared_transforms = shared
            self.packed_shared = None
            if arithmetic == "int4":
                self.packed_shared = [pack_signed_int4(shared[r], group_size=self.tile_in) for r in range(4)]
                self.shared_transforms = None  # no duplicate full-precision copy
            self.symbol_transforms = None
            self.symbol_lut = None
        else:
            self.symbol_transforms = torch.randint(
                0, 16, (experts, 4, width, width), generator=gen, dtype=torch.uint8
            )
            if symbol_lut is None:
                self.symbol_lut = ((torch.arange(16, dtype=torch.int64) * 5 + 3) & 0xF).to(torch.uint8)
            else:
                raw_lut = torch.as_tensor(symbol_lut)
                if raw_lut.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                    raise ValueError("symbol_lut must use an integer dtype")
                if raw_lut.ndim != 1 or raw_lut.numel() != 16:
                    raise ValueError("symbol_lut must contain exactly 16 entries")
                if int(raw_lut.min()) < 0 or int(raw_lut.max()) > 15:
                    raise ValueError("symbol_lut values must lie in 0..15")
                self.symbol_lut = raw_lut.to(device="cpu", dtype=torch.uint8).clone()
            self.bias = torch.randint(0, 16, (self.node_count, width), generator=gen, dtype=torch.uint8)
            self.drive = torch.zeros(self.node_count, width, dtype=torch.uint8)
            self.state = torch.zeros_like(self.drive)
            self.shared_transforms = self.packed_shared = None
            self.gate_transforms = self.expert_left = self.expert_right = None
            self.router = self.expert_bias = None
            self.cell_gate_slope = self.cell_gate_bias = None

        self.cells_executed = 0
        self.cells_skipped = 0
        self.exact_message_macs = 0
        self.sketch_message_macs = 0
        self.selector_score_macs = 0
        self.cell_gate_evaluations = 0
        self.edge_messages_processed = 0
        self.state_payload_bytes_read = 0
        self.state_payload_bytes_written = 0
        self.controller_macs = 0
        if arithmetic != "gf16" and cell_selector != "all" and active_fraction < 1.0:
            self._prepare_cell_metadata(seed)
        else:
            self.sketch_projection = None
            self.shared_cell_energy = None
            self.expert_cell_energy = None
            self.shared_column_energy = None
            self.expert_column_energy = None
            self.sketch_shared = None
            self.sketch_expert_left = None

    def _decode_shared_cell(self, relation: int, cell: int) -> torch.Tensor:
        start = cell * self.tile_in
        end = start + self.tile_in
        if self.packed_shared is None:
            return self.shared_transforms[relation, :, start:end]
        packed = self.packed_shared[relation]
        q = unpack_group(packed.packed, cell, self.tile_in).to(torch.float32)
        scale = packed.scales[:, cell].to(torch.float32).unsqueeze(1)
        return q * scale

    def _prepare_cell_metadata(self, seed: int) -> None:
        """Precompute weight-cell energy and interaction sketches."""
        generator = torch.Generator(device="cpu").manual_seed(seed + 104729)
        self.sketch_projection = torch.empty(4, self.sketch_dim, self.width)
        for relation in range(4):
            raw = torch.randn(self.width, self.sketch_dim, generator=generator)
            orthogonal, _ = torch.linalg.qr(raw, mode="reduced")
            self.sketch_projection[relation] = orthogonal.transpose(0, 1).contiguous()
        self.shared_cell_energy = torch.zeros(4, self.cell_count)
        self.expert_cell_energy = torch.zeros(self.experts, 4, self.cell_count)
        self.shared_column_energy = torch.zeros(4, self.cell_count, self.tile_in)
        self.expert_column_energy = torch.zeros(self.experts, 4, self.cell_count, self.tile_in)
        self.sketch_shared = torch.zeros(4, self.cell_count, self.sketch_dim, self.tile_in)
        self.sketch_expert_left = torch.einsum(
            "rsw,erwk->ersk", self.sketch_projection, self.expert_left
        )
        for relation in range(4):
            projection = self.sketch_projection[relation]
            for cell in range(self.cell_count):
                block = self._decode_shared_cell(relation, cell)
                self.shared_cell_energy[relation, cell] = block.square().sum()
                self.shared_column_energy[relation, cell] = block.square().sum(dim=0)
                self.sketch_shared[relation, cell] = projection @ block
                start = cell * self.tile_in
                end = start + self.tile_in
                for expert in range(self.experts):
                    expert_block = self.expert_left[expert, relation] @ self.expert_right[expert, relation, :, start:end]
                    self.expert_cell_energy[expert, relation, cell] = expert_block.square().sum()
                    self.expert_column_energy[expert, relation, cell] = expert_block.square().sum(dim=0)

    def _select_cells(self, source, relation, expert_ids, route_weights):
        if self.cell_selector == "all" or self.active_fraction >= 1.0:
            return list(range(self.cell_count)), None, 0
        keep = max(1, min(self.cell_count, math.ceil(self.cell_count * self.active_fraction)))
        chunks = [source[i * self.tile_in:(i + 1) * self.tile_in] for i in range(self.cell_count)]
        if self.cell_selector in ("weight", "column_energy"):
            scores = []
            for cell, chunk in enumerate(chunks):
                activation_square = chunk.square()
                activation_energy = activation_square.sum()
                if self.cell_selector == "weight":
                    score = activation_energy * self.shared_cell_energy[relation, cell]
                    for expert, route_weight in zip(expert_ids.tolist(), route_weights):
                        score = score + activation_energy * route_weight.square() * self.expert_cell_energy[expert, relation, cell]
                else:
                    score = torch.sum(activation_square * self.shared_column_energy[relation, cell])
                    for expert, route_weight in zip(expert_ids.tolist(), route_weights):
                        score = score + route_weight.square() * torch.sum(
                            activation_square * self.expert_column_energy[expert, relation, cell]
                        )
                scores.append(score)
            selected = torch.topk(torch.stack(scores), keep).indices.tolist()
            if self.cell_selector == "weight":
                self.selector_score_macs += self.cell_count * (self.tile_in + 1 + len(expert_ids))
            else:
                self.selector_score_macs += self.cell_count * self.tile_in * (1 + len(expert_ids))
            return selected, None, 0

        # Interaction-aware sketch captures reinforcement/cancellation.
        # Its row-orthonormal basis also permits a cheap projected residual
        # correction after exact execution of the selected cells.
        sketches = []
        for cell, chunk in enumerate(chunks):
            z = self.sketch_shared[relation, cell] @ chunk
            for expert, route_weight in zip(expert_ids.tolist(), route_weights):
                latent = self.expert_right[expert, relation, :, cell * self.tile_in:(cell + 1) * self.tile_in] @ chunk
                if self.nonlinear_cell_gates:
                    self.cell_gate_evaluations += latent.numel()
                    latent = F.silu(latent) * torch.sigmoid(
                        latent * self.cell_gate_slope[expert, relation, cell]
                        + self.cell_gate_bias[expert, relation, cell]
                    )
                z = z + route_weight * (self.sketch_expert_left[expert, relation] @ latent)
            sketches.append(z)
        residual = torch.stack(sketches).sum(dim=0)
        remaining = set(range(self.cell_count))
        selected = []
        for _ in range(keep):
            best = max(remaining, key=lambda i: float(2 * torch.dot(sketches[i], residual) - torch.dot(sketches[i], sketches[i])))
            selected.append(best)
            residual = residual - sketches[best]
            remaining.remove(best)
        sketch_macs = self.cell_count * self.sketch_dim * self.tile_in
        sketch_macs += self.cell_count * len(expert_ids) * (
            self.rank * self.tile_in + self.sketch_dim * self.rank
        )
        # Include greedy candidate scoring, residual updates, and P.T @ residual.
        sketch_macs += self.sketch_dim * sum(self.cell_count - i for i in range(keep))
        if self.sketch_residual_correction:
            sketch_macs += self.width * self.sketch_dim
        return selected, residual, sketch_macs

    def inject(self, level: int, coord: tuple[int, ...], value: Any) -> None:
        key = (int(level), tuple(int(v) for v in coord))
        if key not in self.node_ids:
            raise ValueError("unknown lattice coordinate")
        if self.arithmetic == "gf16":
            raw_signal = torch.as_tensor(value).reshape(-1)
            if raw_signal.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                raise ValueError("GF(16) drive must use integer symbols")
            if raw_signal.numel() and (int(raw_signal.min()) < 0 or int(raw_signal.max()) > 15):
                raise ValueError("GF(16) symbols must lie in 0..15")
            signal = raw_signal.to(device="cpu", dtype=torch.uint8)
            if signal.numel() != self.width:
                raise ValueError(f"signal must contain exactly {self.width} values")
            self.drive[self.node_ids[key]] ^= signal
        else:
            signal = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
            if signal.numel() != self.width:
                raise ValueError(f"signal must contain exactly {self.width} values")
            self.drive[self.node_ids[key]] += signal

    def _route_numeric(self, old: torch.Tensor):
        values, indices = torch.topk(old @ self.router, self.top_k)
        return indices, torch.softmax(values, dim=0)

    def _numeric_message(self, source, relation, expert_ids, route_weights):
        selected, sketch_residual, sketch_macs = self._select_cells(source, relation, expert_ids, route_weights)
        self.cells_executed += len(selected)
        self.cells_skipped += self.cell_count - len(selected)
        self.sketch_message_macs += sketch_macs
        self.exact_message_macs += len(selected) * (
            self.width * self.tile_in
            + len(expert_ids) * (self.rank * self.tile_in + self.width * self.rank)
        )
        message = torch.zeros(self.width, dtype=torch.float32)
        for cell in selected:
            start = cell * self.tile_in
            end = start + self.tile_in
            chunk = source[start:end]
            message = message + self._decode_shared_cell(relation, cell) @ chunk
            for expert, route_weight in zip(expert_ids.tolist(), route_weights):
                latent = self.expert_right[expert, relation, :, start:end] @ chunk
                if self.nonlinear_cell_gates:
                    latent = F.silu(latent) * torch.sigmoid(
                        latent * self.cell_gate_slope[expert, relation, cell]
                        + self.cell_gate_bias[expert, relation, cell]
                    )
                    self.cell_gate_evaluations += latent.numel()
                message = message + route_weight * (self.expert_left[expert, relation] @ latent)
        if sketch_residual is not None and self.sketch_residual_correction:
            message = message + self.sketch_projection[relation].transpose(0, 1) @ sketch_residual
        for expert, route_weight in zip(expert_ids.tolist(), route_weights):
            message = message + route_weight * self.expert_bias[expert, relation]
        return message

    def _numeric_update(self, node: int, states: torch.Tensor):
        old = states[node]
        self.controller_macs += self.width * self.experts
        self.controller_macs += (len(self.incoming[node]) + 1) * self.width * self.width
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

    def _account_node_update(self, node: int) -> None:
        """Count logical state-vector payloads, not measured DRAM traffic."""
        element_bytes = self.state.element_size()
        vector_bytes = self.width * element_bytes
        incoming_count = len(self.incoming[node])
        self.edge_messages_processed += incoming_count
        self.state_payload_bytes_read += (incoming_count + 1) * vector_bytes
        self.state_payload_bytes_written += vector_bytes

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
        self.cells_executed = self.cells_skipped = 0
        self.exact_message_macs = self.sketch_message_macs = 0
        self.selector_score_macs = 0
        self.cell_gate_evaluations = 0
        self.edge_messages_processed = 0
        self.state_payload_bytes_read = 0
        self.state_payload_bytes_written = 0
        self.controller_macs = 0

        while queue and events < max_events:
            node = queue.popleft()
            queued[node] = False
            events += 1
            self._account_node_update(node)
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
            not pending, pending, max_delta, tuple(self.expert_uses),
            self.cells_executed, self.cells_skipped,
            self.exact_message_macs, self.sketch_message_macs,
            self.selector_score_macs, self.cell_gate_evaluations, self.edge_messages_processed,
            self.state_payload_bytes_read, self.state_payload_bytes_written,
            self.controller_macs, "event"
        )

    def run_synchronous(self, max_sweeps: int = 1000):
        """Full-node Jacobi sweeps; reference baseline for schedule comparisons."""
        if max_sweeps < 1:
            raise ValueError("max_sweeps must be positive")
        sweeps = updates = changed = 0
        max_delta = 0.0
        self.expert_uses = [0] * self.experts
        self.cells_executed = self.cells_skipped = 0
        self.exact_message_macs = self.sketch_message_macs = 0
        self.selector_score_macs = 0
        self.cell_gate_evaluations = 0
        self.edge_messages_processed = 0
        self.state_payload_bytes_read = 0
        self.state_payload_bytes_written = 0
        self.controller_macs = 0
        converged = False
        for _ in range(max_sweeps):
            previous = self.state.clone()
            next_state = previous.clone()
            sweep_delta = 0.0
            sweep_changed = 0
            for node in range(self.node_count):
                self._account_node_update(node)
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
            converged, not converged, max_delta, tuple(self.expert_uses),
            self.cells_executed, self.cells_skipped,
            self.exact_message_macs, self.sketch_message_macs,
            self.selector_score_macs, self.cell_gate_evaluations, self.edge_messages_processed,
            self.state_payload_bytes_read, self.state_payload_bytes_written,
            self.controller_macs, "synchronous"
        )

    def topology_summary(self):
        relation_counts = [0, 0, 0]
        for edges in self.incoming:
            for _, relation in edges:
                relation_counts[relation] += 1
        if self.arithmetic == "gf16":
            transform_bytes = self.symbol_transforms.numel() * self.symbol_transforms.element_size()
            parameter_count = self.symbol_transforms.numel()
            selector_metadata_bytes = 0
        else:
            gate_bytes = self.gate_transforms.numel() * self.gate_transforms.element_size()
            expert_bytes = (
                self.expert_left.numel() * self.expert_left.element_size()
                + self.expert_right.numel() * self.expert_right.element_size()
                + self.expert_bias.numel() * self.expert_bias.element_size()
                + self.router.numel() * self.router.element_size()
                + self.cell_gate_slope.numel() * self.cell_gate_slope.element_size()
                + self.cell_gate_bias.numel() * self.cell_gate_bias.element_size()
            )
            if self.packed_shared is not None:
                shared_bytes = sum(w.storage_nbytes for w in self.packed_shared)
                shared_count = sum(w.packed.numel() + w.scales.numel() for w in self.packed_shared)
            else:
                shared_bytes = self.shared_transforms.numel() * self.shared_transforms.element_size()
                shared_count = self.shared_transforms.numel()
            transform_bytes = gate_bytes + expert_bytes + shared_bytes
            parameter_count = (
                shared_count + self.gate_transforms.numel() + self.expert_left.numel()
                + self.expert_right.numel() + self.expert_bias.numel() + self.router.numel()
                + self.cell_gate_slope.numel() + self.cell_gate_bias.numel()
            )
            selector_tensors = (self.sketch_projection, self.shared_cell_energy,
                                self.expert_cell_energy, self.shared_column_energy,
                                self.expert_column_energy, self.sketch_shared, self.sketch_expert_left)
            selector_metadata_bytes = (
                sum(t.numel() * t.element_size() for t in selector_tensors)
                if self.sketch_projection is not None else 0
            )
        return {
            "dimensions": len(self.base_shape), "level_shapes": self.level_shapes,
            "nodes": self.node_count, "directed_edges": self.edge_count,
            "lateral_edges": relation_counts[0],
            "fine_to_coarse_edges": relation_counts[1],
            "coarse_to_fine_edges": relation_counts[2],
            "relations": list(self.RELATIONS), "arithmetic": self.arithmetic,
            "experts": self.experts, "top_k": 1 if self.arithmetic == "gf16" else self.top_k,
            "rank": 0 if self.arithmetic == "gf16" else self.rank,
            "tile_in": self.tile_in,
            "sketch_dim": self.sketch_dim if self.arithmetic != "gf16" else 0,
            "cell_selector": self.cell_selector,
            "active_fraction": self.active_fraction,
            "sketch_residual_correction": self.sketch_residual_correction,
            "nonlinear_cell_gates": self.nonlinear_cell_gates,
            "cells_per_message": 0 if self.arithmetic == "gf16" else self.cell_count,
            "state_values": self.state.numel(),
            "state_bytes": self.state.numel() * self.state.element_size(),
            "transform_bytes": transform_bytes,
            "selector_metadata_bytes": selector_metadata_bytes,
            "parameter_count": parameter_count,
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
