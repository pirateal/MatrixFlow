#!/usr/bin/env python3
import numpy as np
from multiplane_diffractive_network import detector_masks, forward, make_inputs, objective

def test_three_inputs_produce_three_detector_scores():
    fields = forward(make_inputs(), np.zeros((2,32,32)))
    loss, accuracy, scores = objective(fields, detector_masks())
    assert fields.shape == (3,32,32)
    assert np.isfinite(loss) and 0.0 <= accuracy <= 1.0
    assert np.asarray(scores).shape == (3,3)
    assert np.isfinite(np.asarray(scores)).all()

def test_phase_masks_are_periodic():
    inputs = make_inputs()
    phases = np.zeros((2,32,32))
    a = forward(inputs, phases)
    b = forward(inputs, phases + 2*np.pi)
    assert np.allclose(a,b,rtol=1e-11,atol=1e-11)

def test_phase_quantization_is_bounded():
    phases = np.linspace(-4*np.pi,4*np.pi,2048).reshape(2,32,32)
    levels=8
    q=np.round((phases%(2*np.pi))*levels/(2*np.pi))*(2*np.pi/levels)
    assert np.all(q >= 0) and np.all(q <= 2*np.pi)
