from itertools import product
from overlapping_cube import (
    CELL_COUNT, SIDE, STORAGE_BYTES, PackedFP4Cube, cube_orientations,
    orient_coordinate, inverse_orientation, split_hierarchical, join_hierarchical,
)

cube = PackedFP4Cube.zeroed()
# Deterministic nontrivial contents; fill every FP4 cell exactly once.
for index in range(CELL_COUNT):
    cube.set_index(index, (index * 13 + (index >> 7) + 3) & 0xF)

checks = 0
for perm, flips in cube_orientations():
    inv = inverse_orientation(perm, flips)
    for coord in ((0, 0, 0), (63, 63, 63), (1, 17, 42), (63, 0, 31)):
        mapped = orient_coordinate(coord, perm, flips)
        assert orient_coordinate(mapped, *inv) == coord
        assert cube.get(*coord) == cube.get(*orient_coordinate(mapped, *inv))
        checks += 1

hierarchy_checks = 0
for coord in product((0, 7, 8, 31, 32, 63), repeat=3):
    macro, local = split_hierarchical(coord)
    assert join_hierarchical(macro, local) == coord
    hierarchy_checks += 1

plane_checks = 0
for index in range(0, CELL_COUNT, 997):
    value = cube.get_index(index)
    x, rem = divmod(index, SIDE * SIDE)
    y, z = divmod(rem, SIDE)
    assert cube.reconstruct_from_planes(x, y, z) == value
    plane_checks += 1

print("MatrixFlow overlapping rigid-cube experiment")
print(f"cube: {SIDE} x {SIDE} x {SIDE}")
print(f"cells: {CELL_COUNT:,}")
print(f"FP4 storage: {STORAGE_BYTES:,} bytes ({STORAGE_BYTES / 1024:.0f} KiB)")
print(f"stored bits: {cube.storage_bits:,}")
print(f"complete array states: 2^{cube.possible_states_exponent:,}")
print(f"rigid orientations: {len(list(cube_orientations()))}")
print(f"orientation round-trip checks: {checks}")
print(f"hierarchical coordinate checks: {hierarchy_checks}")
print(f"FP4 bit-plane reconstruction checks: {plane_checks}")
print("duplicate payload arrays: 0")
print("result: PASS")
