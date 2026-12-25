"""Demonstrate hierarchical reuse and multi-component reconstruction."""
from matrixflow_multidim_fabric import MultidimensionalKnowledgeFabric


def main():
    fabric = MultidimensionalKnowledgeFabric()
    request = (0, 4, 2, 1, 0, 3)
    component_a = (1, 4, 2, 1, 0, 3)
    component_b = (2, 4, 2, 1, 0, 3)
    target = (3, 4, 2, 1, 0, 3)

    # A reusable hierarchical pattern covers multiple concrete coordinates.
    fabric.add_hierarchical_answer(
        (1, None, 2, 1, None, 3), "physics-v1", "precomputed-substructure-A",
    )
    # The second component is stored at an exact coordinate.
    fabric.add_answer(component_b, "physics-v1", "precomputed-substructure-B")
    # The target is reconstructed from both stored components.
    fabric.add_composition(target, (component_a, component_b), "physics-v1")
    # The incoming request routes to the composition's target.
    fabric.add_relationship(request, 5, target, "physics-v1")

    routed = fabric.lookup(request, "physics-v1")
    print("Request:", request)
    print("Routed hit:", routed.hit, "| mode:", routed.mode, "| hops:", routed.hops)
    print("Route:", routed.path)
    print("Stored result:", routed.payload)

    composed = fabric.lookup(target, "physics-v1")
    print("Direct target query:", composed.hit, "| mode:", composed.mode)
    print("Reconstructed components:", composed.payload)
    print("Metrics:", fabric.metrics())


if __name__ == "__main__":
    main()
