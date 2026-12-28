# MatrixFlow five-node RTL hardware network experiment

This experiment uses synthesizable SystemVerilog, not a Python model of the ALU.

Each of five independent GitHub-hosted runner machines:
1. Compiles the same RTL node with Icarus Verilog.
2. Simulates modulo-16 addition, XOR, nonlinear mixing, and rotate/XOR.
3. Emits a 32-bit packet from the simulated hardware, including source, broadcast destination, operation result, sequence, and XOR checksum.
4. Publishes the packet as a run-scoped artifact.

Every runner then downloads and validates all five independently generated hardware packets. This proves that RTL-generated packets survive inter-runner transport and can be decoded and checked by every peer.

**Transport boundary:** this first RTL integration uses GitHub Actions artifacts as the inter-runner message bus. It is real cross-runner data exchange, but not a live socket, Ethernet frame, modem waveform, or physical network controller. The earlier five-node Pinggy experiment established live TCP connectivity separately. The next stage is to bridge this exact RTL packet format into the live TCP/Pinggy fabric.

FP4 in this design is a four-bit MatrixFlow symbol in the range 0..15, not IEEE floating-point FP4.

The module is synthesizable RTL; the testbench and Icarus simulation are verification infrastructure. No physical silicon is created by this workflow. The RTL can later be taken through synthesis and FPGA implementation.
