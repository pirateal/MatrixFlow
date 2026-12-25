from MatrixFlowResearch.cpu_batch import FAMILIES, run_batch


def test_cpu_batch_families_are_exact(tmp_path):
    assert set(FAMILIES) == {"lattice", "fp4_logic", "nonlinear_tensor", "feedback"}
    for family in FAMILIES:
        report = run_batch(family, batch_id=0, batch_size=2, output_dir=str(tmp_path))
        assert report["status"] == "passed"
        assert report["cases"] >= 1
        assert report["elapsed_seconds"] >= 0
        assert report["exact"] is True
