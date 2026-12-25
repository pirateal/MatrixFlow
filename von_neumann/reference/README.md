# Golden reference simulator

This directory will contain the conventional, deterministic stored-program computer used as the correctness oracle for MatrixFlow implementations.

The initial target is an 8-bit, 256-byte unified-memory machine. Keep the ISA small and explicit. Prefer transparent state transitions and instruction traces over clever optimizations.

Run tests from the repository root:

```bash
python -m unittest discover -s von_neumann/reference -v
```

The simulator is a functional reference, not a timing-accurate microarchitecture. Later phases can add micro-operations, bus timing and event-driven implementations without changing the architectural contract.
