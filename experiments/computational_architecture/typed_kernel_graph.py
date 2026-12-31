"""Small typed DAG executor for explicit MatrixFlow kernel/mapping composition.

The graph layer moves opaque byte payloads between declared domains. It never
coerces domains implicitly: every edge must match its source and destination
port declarations exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping

from kernel_contract import KernelInvocation
from kernel_registry import KernelRegistry
from mapping_contract import MappingRegistry

MAX_GRAPH_NODES = 64
MAX_GRAPH_EDGES = 128
MAX_GRAPH_WIRE_BYTES = 65536
MAX_GRAPH_PAYLOAD_BYTES = 1 << 20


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
    if not isinstance(graph.graph_id, str) or not graph.graph_id.strip() or len(graph.graph_id) > 128:
        raise ValueError("graph_id must contain 1..128 characters")
    if len(graph.nodes) > MAX_GRAPH_NODES or len(graph.edges) > MAX_GRAPH_EDGES:
        raise ValueError("graph exceeds node or edge limit")
    by_id = {}
    for node in graph.nodes:
        if not isinstance(node.node_id, str) or not node.node_id.strip() or len(node.node_id) > 128:
            raise ValueError("graph node IDs must contain 1..128 characters")
        if node.node_id in by_id:
            raise ValueError("graph node IDs must be unique")
        if not isinstance(node.kind, str) or node.kind not in {"input", "kernel", "mapping", "output"}:
            raise ValueError(f"unsupported graph node kind: {node.kind}")
        if not isinstance(node.input_domains, Mapping) or not isinstance(node.output_domains, Mapping):
            raise TypeError("graph node ports must be mappings")
        for value in (node.kernel_id, node.mapping_id, node.mapping_direction):
            if value is not None and not isinstance(value, str):
                raise TypeError("graph node identifiers and directions must be strings or null")
        for port, domain in list(node.input_domains.items()) + list(node.output_domains.items()):
            if not isinstance(port, str) or not port or not isinstance(domain, str) or not domain:
                raise ValueError("graph port names and domains must be non-empty strings")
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
    trace: dict[str, bytes] | None = None,
) -> Mapping[str, bytes]:
    order = validate_graph(graph, kernels, mappings)
    input_ids = {node.node_id for node in graph.nodes if node.kind == "input"}
    if set(external_inputs) != input_ids:
        missing = input_ids - set(external_inputs)
        extra = set(external_inputs) - input_ids
        raise ValueError(f"external input set mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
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
            if len(payload) > MAX_GRAPH_PAYLOAD_BYTES:
                raise ValueError("graph input payload exceeds limit")
            values[(node.node_id, "value")] = payload
            if trace is not None:
                trace[f"{node.node_id}.value"] = payload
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
            if set(result.output_payload) != set(node.output_domains):
                raise ValueError("kernel output ports do not match graph declaration")
            for port, payload in result.output_payload.items():
                if len(payload) > MAX_GRAPH_PAYLOAD_BYTES:
                    raise ValueError("graph kernel output exceeds payload limit")
                values[(node.node_id, port)] = payload
                if trace is not None:
                    trace[f"{node.node_id}.{port}"] = payload
        elif node.kind == "mapping":
            edge = incoming[node.node_id][0]
            payload = values[(edge.source_node, edge.source_port)]
            if node.mapping_direction == "forward":
                mapped = mappings.map(node.mapping_id, payload)
            else:
                mapped = mappings.invert(node.mapping_id, payload)
            if len(mapped) > MAX_GRAPH_PAYLOAD_BYTES:
                raise ValueError("graph mapping output exceeds payload limit")
            values[(node.node_id, "value")] = mapped
            if trace is not None:
                trace[f"{node.node_id}.value"] = mapped
        elif node.kind == "output":
            for edge in incoming[node.node_id]:
                outputs[node.node_id] = values[(edge.source_node, edge.source_port)]
    return dict(outputs)



def serialize_graph(graph: TypedKernelGraph) -> bytes:
    """Encode a graph as a bounded, canonical JSON document; no code is serialized."""
    document = {
        "schema": "matrixflow.typed-kernel-graph.v1",
        "graph_id": graph.graph_id,
        "nodes": [
            {
                "node_id": node.node_id,
                "kind": node.kind,
                "input_domains": dict(node.input_domains),
                "output_domains": dict(node.output_domains),
                "kernel_id": node.kernel_id,
                "mapping_id": node.mapping_id,
                "mapping_direction": node.mapping_direction,
            }
            for node in graph.nodes
        ],
        "edges": [
            {
                "source_node": edge.source_node,
                "source_port": edge.source_port,
                "destination_node": edge.destination_node,
                "destination_port": edge.destination_port,
            }
            for edge in graph.edges
        ],
    }
    raw = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > MAX_GRAPH_WIRE_BYTES:
        raise ValueError("serialized graph exceeds wire-size limit")
    return raw


def deserialize_graph(payload: bytes) -> TypedKernelGraph:
    """Decode only the fixed graph schema; executable code and callbacks are never accepted."""
    if not isinstance(payload, bytes):
        raise TypeError("serialized graph must be bytes")
    if not payload or len(payload) > MAX_GRAPH_WIRE_BYTES:
        raise ValueError("serialized graph is empty or exceeds wire-size limit")
    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("serialized graph is not valid UTF-8 JSON") from exc
    if not isinstance(document, dict) or set(document) != {"schema", "graph_id", "nodes", "edges"}:
        raise ValueError("serialized graph has an invalid top-level schema")
    if document["schema"] != "matrixflow.typed-kernel-graph.v1":
        raise ValueError("unsupported serialized graph schema")
    if not isinstance(document["nodes"], list) or not isinstance(document["edges"], list):
        raise ValueError("serialized graph nodes and edges must be arrays")
    if len(document["nodes"]) > MAX_GRAPH_NODES or len(document["edges"]) > MAX_GRAPH_EDGES:
        raise ValueError("serialized graph exceeds node or edge limit")
    nodes = []
    for item in document["nodes"]:
        if not isinstance(item, dict) or set(item) != {
            "node_id", "kind", "input_domains", "output_domains",
            "kernel_id", "mapping_id", "mapping_direction",
        }:
            raise ValueError("serialized graph node has an invalid schema")
        if not isinstance(item["input_domains"], dict) or not isinstance(item["output_domains"], dict):
            raise ValueError("serialized graph port domains must be objects")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in
               list(item["input_domains"].items()) + list(item["output_domains"].items())):
            raise ValueError("serialized graph port names and domains must be strings")
        if not isinstance(item["node_id"], str) or not isinstance(item["kind"], str):
            raise ValueError("serialized graph node ID and kind must be strings")
        for field in ("kernel_id", "mapping_id", "mapping_direction"):
            if item[field] is not None and not isinstance(item[field], str):
                raise ValueError("serialized graph node identifiers must be strings or null")
        nodes.append(GraphNode(
            node_id=item["node_id"], kind=item["kind"],
            input_domains=dict(item["input_domains"]),
            output_domains=dict(item["output_domains"]),
            kernel_id=item["kernel_id"], mapping_id=item["mapping_id"],
            mapping_direction=item["mapping_direction"],
        ))
    edges = []
    for item in document["edges"]:
        if not isinstance(item, dict) or set(item) != {
            "source_node", "source_port", "destination_node", "destination_port",
        } or any(not isinstance(value, str) for value in item.values()):
            raise ValueError("serialized graph edge has an invalid schema")
        edges.append(GraphEdge(**item))
    graph = TypedKernelGraph(document["graph_id"], tuple(nodes), tuple(edges))
    if serialize_graph(graph) != payload:
        raise ValueError("serialized graph is not in canonical form")
    return graph
