"""Six-axis hierarchical relationship fabric: deterministic CPU reference model.

Exact retrieval avoids evaluating the stored result. Hierarchical matching and
component assembly are explicit extra work; this is not a zero-cost model.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, List, Optional, Tuple

Coordinate = Tuple[int, int, int, int, int, int]
Pattern = Tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]]
Context = Hashable


def _coordinate(value: Iterable[int]) -> Coordinate:
    result = tuple(value)
    if len(result) != 6:
        raise ValueError("coordinates must contain exactly six integer axes")
    if any(not isinstance(axis, int) or isinstance(axis, bool) or axis < 0 for axis in result):
        raise ValueError("coordinate axes must be non-negative integers")
    return result  # type: ignore[return-value]


def _pattern(value: Iterable[Optional[int]]) -> Pattern:
    result = tuple(value)
    if len(result) != 6:
        raise ValueError("hierarchy patterns must contain exactly six axes")
    if all(axis is None for axis in result):
        raise ValueError("a hierarchy pattern must constrain at least one axis")
    if any(axis is not None and (
        not isinstance(axis, int) or isinstance(axis, bool) or axis < 0
    ) for axis in result):
        raise ValueError("pattern axes must be non-negative integers or None")
    return result  # type: ignore[return-value]


@dataclass(frozen=True)
class Relationship:
    source: Coordinate
    relation: int
    destination: Coordinate
    context: Context


@dataclass(frozen=True)
class HierarchicalAnswer:
    pattern: Pattern
    context: Context
    payload: object


@dataclass(frozen=True)
class Composition:
    target: Coordinate
    components: Tuple[Coordinate, ...]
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
    """Sparse six-axis store with exact, hierarchical, composed and routed lookup."""

    def __init__(
        self, use_hierarchy_index: bool = True,
        hierarchy_index_strategy: str = "rarest",
    ) -> None:
        if hierarchy_index_strategy not in ("first", "rarest"):
            raise ValueError("hierarchy_index_strategy must be 'first' or 'rarest'")
        self._answers: Dict[Tuple[Coordinate, Context], object] = {}
        self._edges: Dict[Tuple[Coordinate, Context], List[Relationship]] = defaultdict(list)
        self._hierarchy: List[HierarchicalAnswer] = []
        self._use_hierarchy_index = use_hierarchy_index
        self._hierarchy_index_strategy = hierarchy_index_strategy
        self._hierarchy_index: Dict[Tuple[int, int, Context], List[HierarchicalAnswer]] = defaultdict(list)
        self._compositions: Dict[Tuple[Coordinate, Context], Composition] = {}
        self.requests = 0
        self.direct_hits = 0
        self.hierarchical_hits = 0
        self.composed_hits = 0
        self.routed_hits = 0
        self.misses = 0
        self.ambiguous_matches = 0
        self.total_hops = 0
        self.total_records_visited = 0

    def add_answer(self, coordinate: Iterable[int], context: Context, payload: object) -> None:
        self._answers[(_coordinate(coordinate), context)] = payload

    def add_hierarchical_answer(
        self, pattern: Iterable[Optional[int]], context: Context, payload: object,
    ) -> None:
        record = HierarchicalAnswer(_pattern(pattern), context, payload)
        self._hierarchy.append(record)
        # Store each pattern once under one constrained axis. The "first"
        # strategy is the original baseline. "rarest" chooses the currently
        # least-populated eligible bucket, reducing avoidable anchor skew.
        constrained = [
            i for i, value in enumerate(record.pattern) if value is not None
        ]
        if self._hierarchy_index_strategy == "first":
            anchor_axis = constrained[0]
        else:
            anchor_axis = min(
                constrained,
                key=lambda axis: len(self._hierarchy_index.get(
                    (axis, record.pattern[axis], context), ()
                )),
            )
        anchor_value = record.pattern[anchor_axis]
        self._hierarchy_index[(anchor_axis, anchor_value, context)].append(record)

    def add_composition(
        self, target: Iterable[int], components: Iterable[Iterable[int]], context: Context,
    ) -> None:
        target_key = _coordinate(target)
        component_keys = tuple(_coordinate(item) for item in components)
        if not component_keys:
            raise ValueError("a composition must contain at least one component")
        if target_key in component_keys:
            raise ValueError("a composition cannot directly contain its own target")
        self._compositions[(target_key, context)] = Composition(
            target_key, component_keys, context,
        )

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

    def _hierarchical_match(self, coordinate: Coordinate, context: Context):
        matches = []
        if self._use_hierarchy_index:
            candidates = []
            for axis, value in enumerate(coordinate):
                candidates.extend(self._hierarchy_index.get((axis, value, context), ()))
        else:
            candidates = self._hierarchy
        for record in candidates:
            if record.context != context:
                continue
            if all(expected is None or expected == actual
                   for expected, actual in zip(record.pattern, coordinate)):
                specificity = sum(axis is not None for axis in record.pattern)
                matches.append((specificity, record.payload))
        if not matches:
            return "miss", None, len(candidates)
        best = max(item[0] for item in matches)
        payloads = [payload for score, payload in matches if score == best]
        if any(payload != payloads[0] for payload in payloads[1:]):
            return "ambiguous", None, len(candidates)
        return "hit", payloads[0], len(candidates)

    def _component_value(self, coordinate: Coordinate, context: Context):
        key = (coordinate, context)
        if key in self._answers:
            return True, self._answers[key], 1
        status, payload, visited = self._hierarchical_match(coordinate, context)
        return status == "hit", payload, visited

    def _resolve_composition(self, composition: Composition, context: Context):
        values = []
        visited = 1
        for component in composition.components:
            found, value, component_records = self._component_value(component, context)
            visited += component_records
            if not found:
                return False, None, visited
            values.append(value)
        return True, tuple(values), visited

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

        # An explicit composition attached to this exact target takes precedence
        # over a broader wildcard hierarchy pattern for the same address.
        composition = self._compositions.get(direct_key)
        if composition is not None:
            found, composed_payload, visited_components = self._resolve_composition(
                composition, context,
            )
            if found:
                self.composed_hits += 1
                self.total_records_visited += visited_components
                return LookupResult(
                    True, "composed", composed_payload,
                    (start,) + composition.components, 0, visited_components,
                )

        status, payload, hierarchy_records = self._hierarchical_match(start, context)
        if status == "hit":
            self.hierarchical_hits += 1
            self.total_records_visited += hierarchy_records
            return LookupResult(True, "hierarchical", payload, (start,), 0, hierarchy_records)
        if status == "ambiguous":
            self.ambiguous_matches += 1
            self.misses += 1
            self.total_records_visited += hierarchy_records
            return LookupResult(False, "ambiguous", None, (), 0, hierarchy_records)

        queue = deque([(start, (start,), 0)])
        visited = {start}
        records_visited = hierarchy_records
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
                destination_composition = self._compositions.get(answer_key)
                if destination_composition is not None:
                    found, composed_payload, component_records = self._resolve_composition(
                        destination_composition, context,
                    )
                    records_visited += component_records
                    if found:
                        self.routed_hits += 1
                        self.total_hops += next_hops
                        self.total_records_visited += records_visited
                        return LookupResult(
                            True, "routed-composed", composed_payload,
                            next_path + destination_composition.components,
                            next_hops, records_visited,
                        )
                h_status, h_payload, h_visited = self._hierarchical_match(nxt, context)
                records_visited += h_visited
                if h_status == "ambiguous":
                    self.ambiguous_matches += 1
                    continue
                if h_status == "hit":
                    self.routed_hits += 1
                    self.total_hops += next_hops
                    self.total_records_visited += records_visited
                    return LookupResult(
                        True, "routed-hierarchical", h_payload,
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
            "hierarchical_hits": self.hierarchical_hits,
            "composed_hits": self.composed_hits,
            "routed_hits": self.routed_hits,
            "misses": self.misses,
            "ambiguous_matches": self.ambiguous_matches,
            "relationships": edge_count,
            "answers": len(self._answers),
            "hierarchy_records": len(self._hierarchy),
            "hierarchy_index_buckets": len(self._hierarchy_index),
            "hierarchy_index_entries": sum(len(bucket) for bucket in self._hierarchy_index.values()),
            "compositions": len(self._compositions),
            "total_hops": self.total_hops,
            "records_visited": self.total_records_visited,
            "estimated_payload_bytes": (
                len(self._answers) * 32 + edge_count * 40
                + len(self._hierarchy) * 48
                + sum(len(item.components) for item in self._compositions.values()) * 24
            ),
        }
