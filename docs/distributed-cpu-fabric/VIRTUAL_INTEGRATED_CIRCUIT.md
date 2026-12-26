# MatrixFlow VIC: remote circuit tile

The VIC reference model now has a first remote execution edge. A coordinator
connects to a tile over a persistent TCP stream, sends an operation descriptor
and packed FP4 input, and receives a result. The transport uses the existing
MatrixFlow frame format, including SHA-256 payload verification.

## Remote operation

The first remote opcode is `fp4_transform`. The tile executes it through the
same `VirtualCircuit` graph and existing packed FP4 backend. The coordinator
checks sequence, status, node count and output size.

The protocol uses HELLO configuration followed by VIC_TASK/VIC_RESULT frames.
VIC_STOP cleanly closes the application-level session. Each task has a sequence
number; frames have integrity verification. The connection is persistent for
multiple tasks.

## Test

```bash
cc -O3 -Wall -Wextra -fPIC -shared experiments/distributed_tcp_fabric/mf_tcp_native.c -o experiments/distributed_tcp_fabric/libmf_tcp_native.so -lcrypto
PYTHONPATH=experiments/distributed_tcp_fabric python3 -m unittest discover -s experiments/distributed_tcp_fabric -p 'test_mf_vic*.py' -v
```

The remote test uses a real TCP socket pair and checks the returned packed FP4
values against an independent nibble-by-nibble reference calculation.

## Current boundary

This is a remote execution tile, not yet peer-to-peer circuit routing or a
multi-runner orchestration system. The coordinator still initiates each task.
Next work is multiple persistent tile connections, circuit partition placement,
per-edge bounded queues/credits, and remote-to-remote routing.
