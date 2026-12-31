import json
import unittest
from pathlib import Path

from kernel_registry import KernelRegistry
from mapping_contract import MappingDescriptor, MappingProperties, MappingRegistry
from s60_integer_mapping import MAPPING_ID, make_unsigned_integer_s60_mapping_registry
from s60_unsigned_add_adapter import execute_s60_add_invocation
from typed_kernel_graph import (GraphEdge, GraphNode, TypedKernelGraph, execute_graph, validate_graph, serialize_graph, deserialize_graph)


ROOT = Path(__file__).parent
S60_DOMAIN = "unsigned-base60-positional-digits"
UINT_DOMAIN = "canonical-unsigned-big-endian-integer-bytes"


def read_descriptor(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class TypedKernelGraphTests(unittest.TestCase):
    def setUp(self):
        self.descriptor = read_descriptor("s60_unsigned_add_descriptor.json")
        self.kernels = KernelRegistry()
        self.kernels.register(self.descriptor, execute_s60_add_invocation)
        self.mappings = make_unsigned_integer_s60_mapping_registry()

    def make_graph(self):
        nodes = (
            GraphNode("left", "input", {}, {"value": S60_DOMAIN}),
            GraphNode("right", "input", {}, {"value": S60_DOMAIN}),
            GraphNode(
                "add", "kernel", {"left": S60_DOMAIN, "right": S60_DOMAIN},
                {"sum": S60_DOMAIN}, kernel_id=self.descriptor["kernel_id"],
            ),
            GraphNode(
                "decode", "mapping", {"value": S60_DOMAIN}, {"value": UINT_DOMAIN},
                mapping_id=MAPPING_ID, mapping_direction="inverse",
            ),
            GraphNode(
                "reencode", "mapping", {"value": UINT_DOMAIN}, {"value": S60_DOMAIN},
                mapping_id=MAPPING_ID, mapping_direction="forward",
            ),
            GraphNode("result", "output", {"value": S60_DOMAIN}, {}),
        )
        edges = (
            GraphEdge("left", "value", "add", "left"),
            GraphEdge("right", "value", "add", "right"),
            GraphEdge("add", "sum", "decode", "value"),
            GraphEdge("decode", "value", "reencode", "value"),
            GraphEdge("reencode", "value", "result", "value"),
        )
        return TypedKernelGraph("s60-add-roundtrip-graph-v1", nodes, edges)

    def test_s60_add_mapping_roundtrip_graph_preserves_exact_result(self):
        graph = self.make_graph()
        outputs = execute_graph(
            graph, self.kernels, self.mappings,
            {"left": bytes((59, 59)), "right": bytes((1,))},
        )
        self.assertEqual(outputs, {"result": bytes((1, 0, 0))})

    def test_graph_handles_zero_and_large_s60_operands(self):
        graph = self.make_graph()
        fixtures = (
            (bytes((0,)), bytes((0,)), bytes((0,))),
            (bytes((1, 0, 0)), bytes((59,)), bytes((1, 0, 59))),
            (bytes((59, 59, 59, 59)), bytes((1,)), bytes((1, 0, 0, 0, 0))),
        )
        for left, right, expected in fixtures:
            with self.subTest(left=left, right=right):
                actual = execute_graph(
                    graph, self.kernels, self.mappings,
                    {"left": left, "right": right},
                )
                self.assertEqual(actual["result"], expected)

    def test_graph_rejects_implicit_cross_domain_edge(self):
        graph = self.make_graph()
        bad_edges = list(graph.edges)
        bad_edges[2] = GraphEdge("add", "sum", "decode", "value")
        # A malformed node declaration must be rejected before any conversion.
        bad_nodes = list(graph.nodes)
        bad_nodes[3] = GraphNode(
            "decode", "mapping", {"value": "gf16-polynomial-basis"},
            {"value": UINT_DOMAIN}, mapping_id=MAPPING_ID, mapping_direction="inverse",
        )
        bad = TypedKernelGraph(graph.graph_id, tuple(bad_nodes), tuple(bad_edges))
        with self.assertRaisesRegex(ValueError, "domain mismatch"):
            validate_graph(bad, self.kernels, self.mappings)

    def test_graph_rejects_cycle_and_missing_external_input(self):
        graph = self.make_graph()
        cycle_nodes = graph.nodes + (
            GraphNode(
                "cycle_a", "mapping", {"value": S60_DOMAIN}, {"value": UINT_DOMAIN},
                mapping_id=MAPPING_ID, mapping_direction="inverse",
            ),
            GraphNode(
                "cycle_b", "mapping", {"value": UINT_DOMAIN}, {"value": S60_DOMAIN},
                mapping_id=MAPPING_ID, mapping_direction="forward",
            ),
        )
        cyclic = TypedKernelGraph(
            graph.graph_id, cycle_nodes,
            graph.edges + (
                GraphEdge("cycle_a", "value", "cycle_b", "value"),
                GraphEdge("cycle_b", "value", "cycle_a", "value"),
            ),
        )
        with self.assertRaises(ValueError):
            validate_graph(cyclic, self.kernels, self.mappings)
        with self.assertRaisesRegex(ValueError, "external input set mismatch"):
            execute_graph(graph, self.kernels, self.mappings, {"left": bytes((1,))})

    def test_mapping_domain_must_match_direction(self):
        graph = self.make_graph()
        bad_nodes = list(graph.nodes)
        bad_nodes[3] = GraphNode(
            "decode", "mapping", {"value": UINT_DOMAIN},
            {"value": S60_DOMAIN}, mapping_id=MAPPING_ID, mapping_direction="inverse",
        )
        bad = TypedKernelGraph(graph.graph_id, tuple(bad_nodes), graph.edges)
        with self.assertRaisesRegex(ValueError, "domain mismatch"):
            validate_graph(bad, self.kernels, self.mappings)


    def test_graph_wire_roundtrip_and_intermediate_trace(self):
        graph = self.make_graph()
        encoded = serialize_graph(graph)
        decoded = deserialize_graph(encoded)
        self.assertEqual(decoded, graph)
        trace = {}
        result = execute_graph(
            decoded, self.kernels, self.mappings,
            {"left": bytes((59, 59)), "right": bytes((1,))},
            trace=trace,
        )
        self.assertEqual(result["result"], bytes((1, 0, 0)))
        self.assertEqual(trace["add.sum"], bytes((1, 0, 0)))
        self.assertEqual(trace["decode.value"], bytes((14, 16)))
        self.assertEqual(trace["reencode.value"], bytes((1, 0, 0)))

    def test_graph_wire_rejects_noncanonical_or_unknown_schema(self):
        graph = self.make_graph()
        encoded = serialize_graph(graph)
        with self.assertRaisesRegex(ValueError, "canonical"):
            deserialize_graph(encoded.replace(b'"graph_id":"s60-add-roundtrip-graph-v1"',
                                               b'"graph_id": "s60-add-roundtrip-graph-v1"'))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            deserialize_graph(encoded.replace(b"matrixflow.typed-kernel-graph.v1",
                                               b"matrixflow.typed-kernel-graph.v9"))
        with self.assertRaisesRegex(ValueError, "node ID and kind must be strings"):
            deserialize_graph(encoded.replace(b'"node_id":"left"', b'"node_id":[]'))

    def test_graph_external_input_set_is_exact(self):
        with self.assertRaisesRegex(ValueError, "external input set mismatch"):
            execute_graph(
                self.make_graph(), self.kernels, self.mappings,
                {"left": bytes((1,)), "right": bytes((2,)), "extra": bytes((3,))},
            )

    def test_external_input_must_be_bytes(self):
        with self.assertRaisesRegex(TypeError, "must be bytes"):
            execute_graph(
                self.make_graph(), self.kernels, self.mappings,
                {"left": bytearray((1,)), "right": bytes((2,))},
            )


if __name__ == "__main__":
    unittest.main()
