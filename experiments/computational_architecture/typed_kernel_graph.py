"""Small typed DAG executor for explicit MatrixFlow kernel/mapping composition.

The graph layer moves opaque byte payloads between declared domains. It never
coerces domains implicitly: every edge must match its source and destination
port declarations exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from kernel_contract import KernelInvocation
from kernel_registry import KernelRegistry
from mapping_contract import MappingRegistry


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    kind: str
    input_domains: Mapping[str, str]
    output_domains: Mapping[str, str]
    kernel_id: str | None = None
    mapping_id: str | None = None
    mapping_direction: str | None = None


@dataclass(frozen=True)
class GraphEdge:
    source_node: str
    source_port: str
    destination_node: str
    destination_port: str


@dataclass(frozen=True)
class TypedKernelGraph:
    graph_id: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]


def _topological_order(graph: TypedKernelGraph) -> tuple[GraphNode, ...]:
    if not isinstance(graph.graph_id, str) or not graph.graph_id.strip():
        raise ValueError("graph_id must be non-empty")
    by_id = {}
    for node in graph.nodes:
        if not node.node_id or node.node_id in by_id:
            raise ValueError("graph node IDs must be non-empty and unique")
        if node.kind not in {"input", "kernel", "mapping", "output"}:
            raise ValueError(f"unsupported graph node kind: {node.kind}")
        by_id[node.node_id] = node
    if not by_id:
        raise ValueError("graph must contain nodes")

    incoming = {node_id: [] for node_id in by_id}
    outgoing = {node_id: [] for node_id in by_id}
    occupied_inputs = set()
    for edge in graph.edges:
        if edge.source_node not in by_id or edge.destination_node not in by_id:
            raise ValueError("graph edge references an unknown node")
        source = by_id[edge.source_node]
        destination = by_id[edge.destination_node]
        if edge.source_port not in source.output_domains:
            raise ValueError("graph edge references an unknown source port")
        if edge.destination_port not in destination.input_domains:
            raise ValueError("graph edge references an unknown destination port")
        source_domain = source.output_domains[edge.source_port]
        destination_domain = destination.input_domains[edge.destination_port]
        if source_domain != destination_domain:
            raise ValueError(
                f"domain mismatch on {edge.source_node}.{edge.source_port} -> "
                f"{edge.destination_node}.{edge.destination_port}: "
                f"{source_domain} != {destination_domain}"
            )
        target = (edge.destination_node, edge.destination_port)
        if target in occupied_inputs:
            raise ValueError("graph input port has multiple incoming edges")
        occupied_inputs.add(target)
        incoming[edge.destination_node].append(edge)
        outgoing[edge.source_node].append(edge)

    for node in graph.nodes:
        for port in node.input_domains:
            if (node.node_id, port) not in occupied_inputs:
                raise ValueError(f"unconnected input port: {node.node_id}.{port}")
        if node.kind == "input" and node.input_domains:
            raise ValueError("input nodes cannot have input ports")
        if node.kind == "kernel" and not node.kernel_id:
            raise ValueError("kernel node requires kernel_id")
        if node.kind == "mapping" and (
            not node.mapping_id or node.mapping_direction not in {"forward", "inverse"}
        ):
            raise ValueError("mapping node requires mapping_id and direction")
        if node.kind == "output" and not node.input_domains:
            raise ValueError("output node requires an input port")

    ready = [node_id for node_id in by_id if not incoming[node_id]]
    order = []
    while ready:
        current = ready.pop(0)
        order.append(by_id[current])
        for edge in outgoing[current]:
            target = edge.destination_node
            incoming[target].remove(edge)
            if not incoming[target]:
                ready.append(target)
    if len(order) != len(by_id):
        raise ValueError("graph contains a cycle")
    return tuple(order)


def validate_graph(
    graph: TypedKernelGraph,
    kernels: KernelRegistry,
    mappings: MappingRegistry,
) -> tuple[GraphNode, ...]:
    order = _topological_order(graph)
    for node in graph.nodes:
        if node.kind == "kernel":
            descriptor = kernels.describe(node.kernel_id)
            declared_domain = descriptor["state_domain"]["id"]
            if any(domain != declared_domain for domain in node.input_domains.values()):
                raise ValueError("kernel graph input domain does not match kernel descriptor")
            if any(domain != declared_domain for domain in node.output_domains.values()):
                raise ValueError("kernel graph output domain does not match kernel descriptor")
        elif node.kind == "mapping":
            descriptor = mappings.describe(node.mapping_id)
            if node.mapping_direction == "forward":
                expected_input = descriptor.source_domain
                expected_output = descriptor.destination_domain
            else:
                if not descriptor.properties.inverse_available:
                    raise ValueError("graph requests inverse of a non-invertible mapping")
                expected_input = descriptor.destination_domain
                expected_output = descriptor.source_domain
            if dict(node.input_domains) != {"value": expected_input}:
                raise ValueError("mapping input port/domain does not match mapping descriptor")
            if dict(node.output_domains) != {"value": expected_output}:
                raise ValueError("mapping output port/domain does not match mapping descriptor")
    return order


def execute_graph(
    graph: TypedKernelGraph,
    kernels: KernelRegistry,
    mappings: MappingRegistry,
    external_inputs: Mapping[str, bytes],
) -> Mapping[str, bytes]:
    order = validate_graph(graph, kernels, mappings)
    nodes = {node.node_id: node for node in graph.nodes}
    incoming = {node.node_id: [] for node in graph.nodes}
    for edge in graph.edges:
        incoming[edge.destination_node].append(edge)
    values: dict[tuple[str, str], bytes] = {}
    outputs: dict[str, bytes] = {}

    for node in order:
        if node.kind == "input":
            if node.node_id not in external_inputs:
                raise ValueError(f"missing external input: {node.node_id}")
            payload = external_inputs[node.node_id]
            if not isinstance(payload, bytes):
                raise TypeError("graph external inputs must be bytes")
            if set(node.output_domains) != {"value"}:
                raise ValueError("input nodes must expose exactly one value port")
            values[(node.node_id, "value")] = payload
        elif node.kind == "kernel":
            payloads = {
                edge.destination_port: values[(edge.source_node, edge.source_port)]
                for edge in incoming[node.node_id]
            }
            descriptor = kernels.describe(node.kernel_id)
            invocation = KernelInvocation(
                invocation_id=f"{graph.graph_id}:{node.node_id}",
                kernel_id=node.kernel_id,
                contract_version=descriptor["contract_version"],
                kernel_version=descriptor["kernel_version"],
                parameters={},
                input_payload=payloads,
            )
            result = kernels.execute(invocation)
            for port, payload in result.output_payload.items():
                if port not in node.output_domains:
                    raise ValueError(f"kernel returned undeclared graph output: {port}")
                values[(node.node_id, port)] = payload
        elif node.kind == "mapping":
            edge = incoming[node.node_id][0]
            payload = values[(edge.source_node, edge.source_port)]
            if node.mapping_direction == "forward":
                mapped = mappings.map(node.mapping_id, payload)
            else:
                mapped = mappings.invert(node.mapping_id, payload)
            values[(node.node_id, "value")] = mapped
        elif node.kind == "output":
            for edge in incoming[node.node_id]:
                outputs[node.node_id] = values[(edge.source_node, edge.source_port)]
    return dict(outputs)
