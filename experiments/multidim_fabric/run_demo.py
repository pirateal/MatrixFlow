from matrixflow_multidim_fabric import MultidimensionalKnowledgeFabric


def main():
    fabric = MultidimensionalKnowledgeFabric()
    request = (0, 4, 2, 1, 0, 3)
    intermediate = (1, 4, 2, 1, 0, 3)
    resolved = (2, 4, 2, 1, 0, 3)

    fabric.add_relationship(request, 3, intermediate, "physics-v1")
    fabric.add_relationship(intermediate, 9, resolved, "physics-v1")
    fabric.add_answer(resolved, "physics-v1", {"result": "precomputed-result-47"})

    result = fabric.lookup(request, "physics-v1")
    print("Request:", request)
    print("Hit:", result.hit, "| mode:", result.mode, "| hops:", result.hops)
    print("Path:", result.path)
    print("Payload:", result.payload)
    print("Metrics:", fabric.metrics())


if __name__ == "__main__":
    main()
