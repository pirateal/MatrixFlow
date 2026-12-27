import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import sweep

def test_candidate_maps_keep_fp4_domain():
    x = np.arange(256, dtype=np.uint8).reshape(16, 16) & 15
    for y in sweep.nonlinear_candidates(x).values():
        assert y.shape == x.shape
        assert int(y.max()) <= 15

def test_entropy_bounds():
    assert sweep.entropy16(np.zeros((16,), dtype=np.uint8)) == 0.0
    assert abs(sweep.entropy16(np.arange(16, dtype=np.uint8)) - 4.0) < 1e-12
