import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine

def test_lattice_shapes_and_repeatability():
    a = engine.make_lattice((2, 3, 4), seed=7)
    b = engine.make_lattice((2, 3, 4), seed=7)
    assert a.shape == (2, 3, 4)
    assert (a == b).all()
    assert int(a.max()) < 16

def test_nonlinear_map_is_bounded():
    x = engine.make_lattice((4, 4, 4))
    y = engine.nonlinear_lattice(x)
    assert y.shape == x.shape
    assert int(y.max()) < 16

def test_fp4_exact_roundtrip():
    result = engine.fp4_pack_roundtrip(4096)
    assert result["exact"]
    assert result["input_sha256"] == result["reconstructed_sha256"]
    assert result["packed_bytes"] * 2 == result["input_bytes"]

def test_z16_matches_reference():
    result = engine.z16_tiled_matmul(size=48, tile=13)
    assert result["exact_vs_reference"]
