"""Six-axis sparse relationship fabric: deterministic CPU reference model.

This is a lookup/routing prototype, not a claim of zero-cost computation.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, List, Optional, Tuple

Coordinate = Tuple[int, int, int, int, int, int]
Context = Hashable


def _coordinate(value: Iterable[int]) -> Coordinate:
    result = tuple(value)
    if len(result) != 6:
        raise ValueError("coordinates must contain exactly six integer axes")
    if any(not isinstance(axis, int) or isinstance(axis, bool) or axis < 0 for axis in result):
        raise ValueError("coordinate axes must be non-negative integers")
    return result  # type: ignore[return-value]


@dataclass(frozen=True)
class Relationship:
    source: Coordinate
    relation: int
    destination: Coordinate
    context: Context


@dataclass(frozen=True)
class LookupResult:
    hit: bool
    mode: str
    payload: Optional[object]
    path: Tuple[Coordinate, ...]
    hops: int
    records_visited: int


class MultidimensionalKnowledgeFabric:
    """Sparse six-axis answer store with context-safe relationship routing."""

    def __init__(self) -> None:
        self._answers: Dict[Tuple[Coordinate, Context], object] = {}
        self._edges: Dict[Tuple[Coordinate, Context], List[Relationship]] = defaultdict(list)
        self.requests = 0
        self.direct_hits = 0
        self.routed_hits = 0
        self.misses = 0
        self.total_hops = 0
        self.total_records_visited = 0

    def add_answer(self, coordinate: Iterable[int], context: Context, payload: object) -> None:
        key = (_coordinate(coordinate), context)
        self._answers[key] = payload

    def add_relationship(
        self, source: Iterable[int], relation: int,
        destination: Iterable[int], context: Context,
    ) -> None:
        if not isinstance(relation, int) or isinstance(relation, bool) or not 0 <= relation <= 15:
            raise ValueError("relation code must fit an FP4 identifier (0..15)")
        src, dst = _coordinate(source), _coordinate(destination)
        edge = Relationship(src, relation, dst, context)
        bucket = self._edges[(src, context)]
        if edge not in bucket:
            bucket.append(edge)
            bucket.sort(key=lambda item: (item.relation, item.destination))

    def lookup(
        self, coordinate: Iterable[int], context: Context, max_hops: int = 8,
    ) -> LookupResult:
        start = _coordinate(coordinate)
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        self.requests += 1

        direct_key = (start, context)
        if direct_key in self._answers:
            self.direct_hits += 1
            self.total_records_visited += 1
            return LookupResult(True, "direct", self._answers[direct_key], (start,), 0, 1)

        queue = deque([(start, (start,), 0)])
        visited = {start}
        records_visited = 0
        while queue:
            node, path, hops = queue.popleft()
            if hops >= max_hops:
                continue
            edges = self._edges.get((node, context), ())
            records_visited += len(edges)
            for edge in edges:
                nxt = edge.destination
                if nxt in visited:
                    continue
                visited.add(nxt)
                next_path = path + (nxt,)
                next_hops = hops + 1
                answer_key = (nxt, context)
                if answer_key in self._answers:
                    self.routed_hits += 1
                    self.total_hops += next_hops
                    self.total_records_visited += records_visited
                    return LookupResult(
                        True, "routed", self._answers[answer_key],
                        next_path, next_hops, records_visited,
                    )
                queue.append((nxt, next_path, next_hops))

        self.misses += 1
        self.total_records_visited += records_visited
        return LookupResult(False, "miss", None, (), 0, records_visited)

    def metrics(self) -> dict:
        edge_count = sum(len(edges) for edges in self._edges.values())
        return {
            "requests": self.requests,
            "direct_hits": self.direct_hits,
            "routed_hits": self.routed_hits,
            "misses": self.misses,
            "relationships": edge_count,
            "answers": len(self._answers),
            "total_hops": self.total_hops,
            "records_visited": self.total_records_visited,
            "estimated_payload_bytes": len(self._answers) * 32 + edge_count * 40,
        }
