# MatrixFlow FP4 LUT terminal challenge

Implement a CPU-only, standard-library FP4 logic primitive in `fp4_lut.py`.

Required API:
- `apply_lut(table: int, a: int, b: int) -> int`: apply one 4-bit truth table independently to four packed bit lanes. Lane input index is `(a_i << 1) | b_i`; output bit is `(table >> index) & 1`.
- `truth_table(function) -> int`: evaluate a binary Boolean callable for inputs (0,0), (0,1), (1,0), (1,1), packing outputs into bits 0..3 in that order.
- `compose_unary(first: int, second: int) -> int`: compose two unary truth tables encoded in their low four bits.

Validation:
- Tables and packed operands must be integer values 0..15.
- Reject bool where an integer operand is expected.
- `truth_table` accepts a callable and requires each result to be exactly 0 or 1 (bool is acceptable).
- No third-party packages, GPU/CUDA, network, shell execution or repository writes.

The builder gets write access to only `fp4_lut.py`. The reviewer is read-only. Both agents must use the provided terminal and independently run the full tests. The terminal runs inside Docker with networking disabled, 1 GiB RAM, one CPU, 64 PIDs, and a read-only container root; only the task workspace is writable.

Acceptance tests exhaust all 16 truth tables × all 16 × 16 packed operand pairs, check common Boolean functions, validate invalid inputs, and exhaustively test unary composition.
