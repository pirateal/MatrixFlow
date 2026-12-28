import torch

from torch_lora_cpu_pilot import lattice16, run


def test_lattice16_has_sixteen_levels():
    values = torch.linspace(-1, 1, 100)
    quantized = lattice16(values)
    assert torch.isfinite(quantized).all()
    assert torch.unique(quantized).numel() <= 16


def test_lora_training_reduces_error_and_freezes_base():
    result = run(steps=250, seed=1234)
    assert result["status"] == "pass"
    assert result["base_weights_frozen"] is True
    assert result["test_mse_fp32"] < result["initial_test_mse"]
    assert result["trainable_adapter_parameters"] == 56
    assert result["full_matrix_parameters"] == 192
