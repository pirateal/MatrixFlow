# MatrixFlow Bitcoin SHA-256d Bit-Plane Experiment

## Objective

Test whether MatrixFlow's bit-plane execution model can accelerate the exact double-SHA-256 (SHA256d) operation used by Bitcoin block-header proof of work.

Bitcoin serializes an 80-byte block header and hashes it twice with SHA-256. The nonce is a 32-bit field varied during proof-of-work search. References: Bitcoin Developer Reference, Block Headers; NIST FIPS 180-4, SHA-256.

## Implementation

- 64 independent nonce candidates are represented across 64 lanes of 64-bit bit-plane words.
- SHA-256 Boolean functions (XOR, AND, NOT, choice, majority) operate across all lanes.
- Rotations and shifts are bit-plane index operations.
- 32-bit modular addition is implemented with bit-sliced carry propagation.
- The benchmark uses a fixed Bitcoin genesis-header template and varies the nonce.
- The first SHA-256 of the 80-byte header uses two compression blocks; the second SHA-256 of the 32-byte digest uses one block.
- OpenSSL SHA256 is the conventional optimized library baseline.
- The genesis block nonce is checked against its known double-SHA-256 digest, and every tested nonce result is compared byte-for-byte with OpenSSL.

## Verified initial result

GitHub Actions run [#52954074349](https://github.com/pirateal/MatrixFlow/actions/runs/52954074349) passed on both Ubuntu 24.04 architectures. Each runner hashed 4,096 nonce candidates, checked the Bitcoin genesis known-answer vector, and compared every bit-plane digest byte-for-byte with OpenSSL.

| Runner | OpenSSL SHA256d | 64-lane bit-plane | Bit-plane / OpenSSL |
|---|---:|---:|---:|
| x86-64 AMD EPYC 7763 | 1.543M hashes/s | 307.0K hashes/s | 0.199x |
| ARM64 Neoverse-N2 | 1.117M hashes/s | 313.5K hashes/s | 0.281x |

The first implementation is therefore slower than OpenSSL: approximately 5.03x slower on this x86 runner and 3.56x slower on ARM. This is a useful negative result, not a failed correctness test. It confirms exact SHA256d logic across 64 lanes, while exposing the cost of software bit-sliced carry propagation and the strength of OpenSSL's CPU-specific SHA acceleration.

The current prototype recomputes the first 64 bytes of the fixed header for each 64-nonce batch. A mining-oriented optimization should precompute the first-block SHA-256 midstate once, then process the nonce-dependent second block and final SHA256. Further comparison should include specialized multi-buffer SHA256 and architecture-native SHA instructions. Do not interpret the current result as evidence of mining competitiveness.

## Interpretation

This measures hash throughput, not successful mining probability or profitability. It does not submit work to a pool or the Bitcoin network. It is a software bit-plane implementation, not dedicated mining silicon.

The comparison is intentionally demanding: OpenSSL may use CPU SHA extensions (for example, SHA-NI or ARM cryptographic instructions). If MatrixFlow loses, the result still identifies whether bit-plane carry propagation or conversion overhead is the bottleneck. If it wins, follow-up work must compare against specialized multi-buffer SHA-256 implementations and real mining kernels.

## Reproduction

```sh
g++ -O3 -DNDEBUG -std=c++17 experiments/real_workloads/bitcoin_sha256d_bitplane.cpp -lcrypto -o bitcoin_sha256d_bench
./bitcoin_sha256d_bench 4096
```

The test runs on Ubuntu x86-64 and ARM64 runners and reports exactness, hashes/second, and the MatrixFlow/OpenSSL throughput ratio.
