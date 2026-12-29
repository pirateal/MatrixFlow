#!/usr/bin/env python3
import numpy as np
from multiplane_diffractive_network import detector_masks,forward,make_inputs,objective,quantize

def test_two_and_three_plane_shapes():
 inputs=make_inputs()
 for planes in (2,3):
  fields=forward(inputs,np.zeros((planes,32,32))); loss,acc,scores,share=objective(fields,detector_masks())
  assert fields.shape==(3,32,32) and np.isfinite(loss) and 0<=acc<=1 and 0<=share<=1
  assert np.asarray(scores).shape==(3,3)

def test_phase_masks_periodic():
 inputs=make_inputs(); phases=np.zeros((3,32,32))
 assert np.allclose(forward(inputs,phases),forward(inputs,phases+2*np.pi),rtol=1e-11,atol=1e-11)

def test_quantization_levels():
 phases=np.linspace(-4*np.pi,4*np.pi,3072).reshape(3,32,32)
 for bits in (1,2,3,4):
  q=quantize(phases,2**bits)
  assert np.all(q>=0) and np.all(q<=2*np.pi)
