"""MatrixFlow FP4 circuit graph runtime.

The graph is the circuit description: components expose FP4 ports and wires
connect ports. The runtime propagates component states; callers do not write
a separate program for each circuit.
"""
from __future__ import annotations
from collections import defaultdict, deque
from typing import Dict

FP4_MAX = 15

def fp4(value: int) -> int:
    value = int(value)
    if not 0 <= value <= FP4_MAX:
        raise ValueError(f"FP4 signal must be in 0..15, got {value}")
    return value

class Component:
    """Base circuit element with named input/output pins."""
    sequential = False
    def __init__(self, name: str, inputs: dict[str, int] | None = None,
                 outputs: dict[str, int] | None = None):
        self.name = name
        self.input_defaults = {k: fp4(v) for k, v in (inputs or {}).items()}
        self.outputs = {k: fp4(v) for k, v in (outputs or {}).items()}
    def evaluate(self, pins: dict[str, int]) -> dict[str, int]:
        return {}
    def tick(self, pins: dict[str, int]) -> None:
        pass

class Circuit:
    """A reusable component graph with named pin-to-pin connections."""
    def __init__(self, name: str = "circuit"):
        self.name = name
        self.components: dict[str, Component] = {}
        self.wires: dict[tuple[str, str], tuple[str, str]] = {}
        self._order: list[str] | None = None

    def add(self, component: Component) -> Component:
        if component.name in self.components:
            raise ValueError(f"duplicate component name: {component.name}")
        self.components[component.name] = component
        self._order = None
        return component

    def connect(self, source: Component, output_pin: str,
                target: Component, input_pin: str) -> None:
        if self.components.get(source.name) is not source or self.components.get(target.name) is not target:
            raise ValueError("both components must be added to this circuit")
        if output_pin not in source.outputs:
            raise ValueError(f"{source.name} has no output pin {output_pin}")
        if input_pin not in target.input_defaults:
            raise ValueError(f"{target.name} has no input pin {input_pin}")
        key = (target.name, input_pin)
        if key in self.wires:
            raise ValueError(f"input already connected: {target.name}.{input_pin}")
        self.wires[key] = (source.name, output_pin)
        self._order = None

    def _combinational_order(self) -> list[str]:
        nodes = [n for n, c in self.components.items() if not c.sequential]
        indegree = {n: 0 for n in nodes}
        edges: dict[str, list[str]] = defaultdict(list)
        for (dst, _), (src, _) in self.wires.items():
            if src in indegree and dst in indegree:
                edges[src].append(dst)
                indegree[dst] += 1
        queue = deque(n for n in nodes if indegree[n] == 0)
        order = []
        while queue:
            n = queue.popleft()
            order.append(n)
            for dst in edges[n]:
                indegree[dst] -= 1
                if indegree[dst] == 0:
                    queue.append(dst)
        if len(order) != len(nodes):
            raise ValueError("combinational loop detected; use a sequential component to break feedback")
        return order

    def _pins(self, component: Component) -> dict[str, int]:
        pins = dict(component.input_defaults)
        for pin in pins:
            source = self.wires.get((component.name, pin))
            if source:
                src_name, src_pin = source
                pins[pin] = self.components[src_name].outputs[src_pin]
        return pins

    def propagate(self) -> None:
        if self._order is None:
            self._order = self._combinational_order()
        for name in self._order:
            component = self.components[name]
            updates = component.evaluate(self._pins(component))
            for pin, value in updates.items():
                if pin not in component.outputs:
                    raise ValueError(f"{name} wrote unknown output {pin}")
                component.outputs[pin] = fp4(value)

    def step(self) -> None:
        """Propagate combinational signals, then clock all stateful components."""
        self.propagate()
        # Every sequential element samples the same pre-edge circuit state.
        sampled = {n: self._pins(c) for n, c in self.components.items() if c.sequential}
        for name, component in self.components.items():
            if component.sequential:
                component.tick(sampled[name])

    def signal(self, component: Component, output_pin: str) -> int:
        return component.outputs[output_pin]
