"""Independent global-coordinate reference for the weighted GF(16) 4D torus."""
from __future__ import annotations

SHAPE = (2, 2, 4, 4)
POLYNOMIAL = 0x13

def gf16_mul(a: int, b: int) -> int:
    out = 0
    for _ in range(4):
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a & 0x10:
            a ^= POLYNOMIAL
    return out & 0x0F

GF16_MUL = tuple(tuple(gf16_mul(a, b) for b in range(16)) for a in range(16))

def sbox(value: int) -> int:
    inverse = 0 if value == 0 else next(y for y in range(1, 16) if GF16_MUL[value][y] == 1)
    return (((inverse << 1) | (inverse >> 3)) ^ 9) & 0x0F

def global_index(a: int, b: int, c: int, d: int, dims: tuple[int, int, int, int]) -> int:
    return ((a * dims[1] + b) * dims[2] + c) * dims[3] + d

def run_weighted_4d_reference(state, inputs, tiles_per_axis: int, iterations: int):
    """Run synchronous recurrence using a flat global-coordinate representation."""
    if tiles_per_axis < 2 or iterations < 0:
        raise ValueError("tiles_per_axis must be >= 2 and iterations must be >= 0")
    dims = tuple(extent * tiles_per_axis for extent in SHAPE)
    count = dims[0] * dims[1] * dims[2] * dims[3]
    if len(state) != count or len(inputs) != count:
        raise ValueError(f"state and inputs must each contain {count} GF(16) symbols")
    if any(not isinstance(x, int) or x < 0 or x > 15 for x in state) or any(not isinstance(x, int) or x < 0 or x > 15 for x in inputs):
        raise ValueError("GF(16) symbols must be integers in [0, 15]")
    current = list(state)
    for _ in range(iterations):
        nxt = [0] * count
        for a in range(dims[0]):
            for b in range(dims[1]):
                for c in range(dims[2]):
                    for d in range(dims[3]):
                        here = global_index(a, b, c, d, dims)
                        tile = (a // 2, b // 2, c // 4, d // 4)
                        neighbours = ((a-1,b,c,d),(a+1,b,c,d),(a,b-1,c,d),(a,b+1,c,d),
                                      (a,b,c-1,d),(a,b,c+1,d),(a,b,c,d-1),(a,b,c,d+1))
                        value = current[here] ^ inputs[here]
                        for direction, point in enumerate(neighbours):
                            wrapped = tuple(point[axis] % dims[axis] for axis in range(4))
                            neighbour = current[global_index(*wrapped, dims)]
                            coefficient = 1 + ((3*tile[0] + 5*tile[1] + 7*tile[2] + 11*tile[3] + 2*direction) % 15)
                            value ^= GF16_MUL[coefficient][neighbour]
                        nxt[here] = sbox(value)
        current = nxt
    return current

def deterministic_fixture(tiles_per_axis: int):
    dims = tuple(extent * tiles_per_axis for extent in SHAPE)
    count = dims[0] * dims[1] * dims[2] * dims[3]
    seed = 0x4D463432
    state, inputs = [], []
    for _ in range(count):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        state.append((seed >> 24) & 15)
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        inputs.append((seed >> 24) & 15)
    return state, inputs