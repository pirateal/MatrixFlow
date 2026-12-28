"""CPU reference models for a scalable MoE inference control/memory plane.

This module accounts for KV and expert-cache capacity without allocating the
model-sized payloads. It is an architecture simulator, not a measured NPU.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Sequence


@dataclass(frozen=True)
class ModelProfile:
    name: str
    layers: int
    hidden_size: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    experts: int
    top_k: int
    expert_intermediate: int
    weight_bits: int = 4
    kv_bytes: float = 2.0

    def __post_init__(self) -> None:
        positive = (self.layers, self.hidden_size, self.attention_heads,
                    self.kv_heads, self.head_dim, self.experts, self.top_k,
                    self.expert_intermediate, self.weight_bits)
        if any(v <= 0 for v in positive):
            raise ValueError("model dimensions and bit widths must be positive")
        if self.kv_heads > self.attention_heads or self.top_k > self.experts:
            raise ValueError("invalid KV-head or expert top-k count")
        if self.kv_bytes <= 0:
            raise ValueError("kv_bytes must be positive")

    @property
    def query_projection_size(self) -> int:
        return self.attention_heads * self.head_dim

    @property
    def kv_bytes_per_token(self) -> int:
        return math.ceil(self.layers * 2 * self.kv_heads *
                         self.head_dim * self.kv_bytes)

    @property
    def expert_bytes_per_layer(self) -> int:
        params = 3 * self.hidden_size * self.expert_intermediate
        return math.ceil(params * self.weight_bits / 8)

    @property
    def active_expert_bytes_per_layer(self) -> int:
        return self.top_k * self.expert_bytes_per_layer

    @property
    def all_expert_bytes(self) -> int:
        return self.layers * self.experts * self.expert_bytes_per_layer

    def kv_bytes_for_tokens(self, tokens: int, sequences: int = 1) -> int:
        if tokens < 0 or sequences < 1:
            raise ValueError("tokens must be non-negative and sequences positive")
        return tokens * sequences * self.kv_bytes_per_token


# Representative model dimensions; verify exact checkpoint revision before loading.
MIXTRAL_8X7B = ModelProfile(
    name="Mixtral-8x7B (INT4 weights / FP16 KV)",
    layers=32, hidden_size=4096, attention_heads=32, kv_heads=8,
    head_dim=128, experts=8, top_k=2, expert_intermediate=14336,
    weight_bits=4, kv_bytes=2.0,
)
OLMOE_1B_7B = ModelProfile(
    name="OLMoE-1B-7B (INT4 weights / FP16 KV)",
    layers=16, hidden_size=2048, attention_heads=16, kv_heads=16,
    head_dim=128, experts=64, top_k=8, expert_intermediate=1024,
    weight_bits=4, kv_bytes=2.0,
)


QWEN3_30B_A3B_INSTRUCT_2507 = ModelProfile(
    name="Qwen3-30B-A3B-Instruct-2507 (INT4 weights / FP16 KV)",
    layers=48, hidden_size=2048, attention_heads=32, kv_heads=4,
    head_dim=128, experts=128, top_k=8, expert_intermediate=768,
    weight_bits=4, kv_bytes=2.0,
)


class CacheCapacityError(RuntimeError):
    pass


class CacheTier(IntEnum):
    LOCAL = 0
    HOST = 1
    NVME = 2
    REMOTE = 3


@dataclass
class KVPage:
    page_id: int
    token_count: int
    tier: CacheTier
    references: int = 1


class PagedKVCache:
    """Paged KV allocator with prefix sharing and copy-on-write.

    Payload bytes are accounted but not allocated, enabling large-context
    capacity experiments on ordinary CPU runners.
    """

    def __init__(self, kv_bytes_per_token: int, page_tokens: int = 16,
                 tier_capacities: dict[CacheTier, int] | None = None):
        if kv_bytes_per_token <= 0 or page_tokens <= 0:
            raise ValueError("KV bytes/token and page_tokens must be positive")
        self.kv_bytes_per_token = int(kv_bytes_per_token)
        self.page_tokens = int(page_tokens)
        self.page_bytes = self.kv_bytes_per_token * self.page_tokens
        self.capacities = dict(tier_capacities or {
            CacheTier.LOCAL: 64 * 1024**2,
            CacheTier.HOST: 8 * 1024**3,
            CacheTier.NVME: 256 * 1024**3,
            CacheTier.REMOTE: 1024 * 1024**3,
        })
        self.used = {tier: 0 for tier in CacheTier}
        self.pages: dict[int, KVPage] = {}
        self.sequences: dict[str, list[int]] = {}
        self.sequence_tokens: dict[str, int] = {}
        self._next_page_id = 0

    def _allocate(self, token_count: int, preferred: CacheTier | None = None) -> KVPage:
        order = [preferred] if preferred is not None else list(CacheTier)
        if preferred is not None:
            order += [tier for tier in CacheTier if tier != preferred]
        for tier in order:
            if self.used[tier] + self.page_bytes <= self.capacities.get(tier, 0):
                page = KVPage(self._next_page_id, token_count, tier)
                self._next_page_id += 1
                self.pages[page.page_id] = page
                self.used[tier] += self.page_bytes
                return page
        raise CacheCapacityError(f"cannot allocate {self.page_bytes} byte KV page")

    def create_sequence(self, sequence_id: str) -> None:
        if sequence_id in self.sequences:
            raise ValueError(f"sequence already exists: {sequence_id}")
        self.sequences[sequence_id] = []
        self.sequence_tokens[sequence_id] = 0

    def append(self, sequence_id: str, token_count: int) -> None:
        if sequence_id not in self.sequences:
            raise KeyError(sequence_id)
        if token_count < 0:
            raise ValueError("token_count cannot be negative")
        remaining = token_count
        while remaining:
            page_ids = self.sequences[sequence_id]
            tail = self.pages[page_ids[-1]] if page_ids else None
            if tail is None or tail.token_count == self.page_tokens:
                tail = self._allocate(0)
                page_ids.append(tail.page_id)
            elif tail.references > 1:
                replacement = self._allocate(tail.token_count, preferred=tail.tier)
                tail.references -= 1
                page_ids[-1] = replacement.page_id
                tail = replacement
            take = min(remaining, self.page_tokens - tail.token_count)
            tail.token_count += take
            self.sequence_tokens[sequence_id] += take
            remaining -= take

    def fork_prefix(self, source_id: str, child_id: str,
                    prefix_tokens: int | None = None) -> None:
        if source_id not in self.sequences:
            raise KeyError(source_id)
        if child_id in self.sequences:
            raise ValueError(f"sequence already exists: {child_id}")
        total = self.sequence_tokens[source_id]
        count = total if prefix_tokens is None else prefix_tokens
        if count < 0 or count > total:
            raise ValueError("prefix_tokens outside source sequence")
        self.sequences[child_id] = []
        self.sequence_tokens[child_id] = count
        remaining = count
        for page_id in self.sequences[source_id]:
            if remaining <= 0:
                break
            page = self.pages[page_id]
            take = min(remaining, page.token_count)
            if take == page.token_count:
                page.references += 1
                self.sequences[child_id].append(page_id)
            else:
                copied = self._allocate(take, preferred=page.tier)
                self.sequences[child_id].append(copied.page_id)
            remaining -= take

    def move_page(self, page_id: int, destination: CacheTier) -> None:
        page = self.pages[page_id]
        if page.tier == destination:
            return
        if self.used[destination] + self.page_bytes > self.capacities.get(destination, 0):
            raise CacheCapacityError(f"insufficient capacity in {destination.name}")
        self.used[page.tier] -= self.page_bytes
        self.used[destination] += self.page_bytes
        page.tier = destination

    def release(self, sequence_id: str) -> None:
        if sequence_id not in self.sequences:
            raise KeyError(sequence_id)
        for page_id in self.sequences.pop(sequence_id):
            page = self.pages[page_id]
            page.references -= 1
            if page.references == 0:
                self.used[page.tier] -= self.page_bytes
                del self.pages[page_id]
        del self.sequence_tokens[sequence_id]

    def stats(self) -> dict:
        logical_tokens = sum(self.sequence_tokens.values())
        physical_bytes = len(self.pages) * self.page_bytes
        logical_bytes = logical_tokens * self.kv_bytes_per_token
        return {
            "logical_sequences": len(self.sequences),
            "logical_tokens": logical_tokens,
            "physical_pages": len(self.pages),
            "page_bytes": self.page_bytes,
            "physical_bytes": physical_bytes,
            "logical_bytes": logical_bytes,
            "internal_fragmentation_bytes": physical_bytes - logical_bytes,
            "tier_used_bytes": {tier.name.lower(): self.used[tier] for tier in CacheTier},
        }


class TopKRouter:
    @staticmethod
    def route(logits: Sequence[float], top_k: int) -> list[tuple[int, float]]:
        if not logits or not 1 <= top_k <= len(logits):
            raise ValueError("top_k must be in [1, number of experts]")
        if any(not math.isfinite(float(v)) for v in logits):
            raise ValueError("router logits must be finite")
        chosen = sorted(range(len(logits)), key=lambda i: (-float(logits[i]), i))[:top_k]
        peak = max(float(logits[i]) for i in chosen)
        exps = [math.exp(float(logits[i]) - peak) for i in chosen]
        total = sum(exps)
        return [(expert, value / total) for expert, value in zip(chosen, exps)]

    @classmethod
    def dispatch(cls, batch_logits: Sequence[Sequence[float]], top_k: int) -> dict[int, list[tuple[int, float]]]:
        grouped: dict[int, list[tuple[int, float]]] = {}
        for token_index, logits in enumerate(batch_logits):
            for expert, weight in cls.route(logits, top_k):
                grouped.setdefault(expert, []).append((token_index, weight))
        return grouped


class ExpertWeightCache:
    """LRU model of resident expert banks; payloads are not materialized."""

    def __init__(self, capacity_bytes: int):
        if capacity_bytes < 0:
            raise ValueError("capacity_bytes cannot be negative")
        self.capacity_bytes = capacity_bytes
        self.entries: OrderedDict[int, int] = OrderedDict()
        self.used_bytes = 0
        self.hits = self.misses = self.evictions = self.bytes_loaded = 0

    def access(self, expert_id: int, weight_bytes: int) -> bool:
        if expert_id < 0 or weight_bytes <= 0:
            raise ValueError("invalid expert ID or weight size")
        if expert_id in self.entries:
            self.hits += 1
            self.entries.move_to_end(expert_id)
            return True
        self.misses += 1
        if weight_bytes > self.capacity_bytes:
            self.bytes_loaded += weight_bytes
            return False
        while self.used_bytes + weight_bytes > self.capacity_bytes and self.entries:
            _, evicted_bytes = self.entries.popitem(last=False)
            self.used_bytes -= evicted_bytes
            self.evictions += 1
        self.entries[expert_id] = weight_bytes
        self.used_bytes += weight_bytes
        self.bytes_loaded += weight_bytes
        return False

    def stats(self) -> dict:
        return {
            "resident_experts": list(self.entries.keys()),
            "used_bytes": self.used_bytes,
            "capacity_bytes": self.capacity_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "bytes_loaded": self.bytes_loaded,
        }


class ExpertShardMap:
    """Round-robin expert placement and per-layer network traffic estimator."""

    def __init__(self, num_experts: int, workers: int):
        if num_experts <= 0 or workers <= 0:
            raise ValueError("num_experts and workers must be positive")
        self.num_experts = num_experts
        self.workers = workers
        self.owner = {expert: expert % workers for expert in range(num_experts)}

    def plan(self, batch_logits: Sequence[Sequence[float]], top_k: int,
             hidden_size: int, activation_bytes: int = 2) -> dict:
        if hidden_size <= 0 or activation_bytes <= 0:
            raise ValueError("hidden_size and activation_bytes must be positive")
        worker_assignments = {worker: [] for worker in range(self.workers)}
        unique_workers_per_token = []
        for token_index, logits in enumerate(batch_logits):
            selected = TopKRouter.route(logits, top_k)
            token_workers = set()
            for expert_id, router_weight in selected:
                worker_id = self.owner[expert_id]
                token_workers.add(worker_id)
                worker_assignments[worker_id].append({
                    "token": token_index,
                    "expert": expert_id,
                    "router_weight": router_weight,
                })
            unique_workers_per_token.append(len(token_workers))
        vector_bytes = hidden_size * activation_bytes
        worker_token_pairs = sum(unique_workers_per_token)
        activation_bytes_sent = worker_token_pairs * vector_bytes
        partial_output_bytes_returned = worker_token_pairs * vector_bytes
        return {
            "workers": self.workers,
            "experts": self.num_experts,
            "tokens": len(batch_logits),
            "top_k": top_k,
            "assignments": sum(len(v) for v in worker_assignments.values()),
            "unique_workers_per_token": unique_workers_per_token,
            "worker_expert_counts": {
                str(worker): len(items) for worker, items in worker_assignments.items()
            },
            "activation_bytes_sent": activation_bytes_sent,
            "partial_output_bytes_returned": partial_output_bytes_returned,
            "estimated_total_bytes_per_layer": (
                activation_bytes_sent + partial_output_bytes_returned
            ),
            "note": "One activation broadcast per token/worker and one locally aggregated partial output returned per token/worker; excludes framing, transport and retries.",
        }
