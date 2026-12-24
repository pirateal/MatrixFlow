"""Integration tests for the real-checkpoint Safetensors ingestion path.

These fixtures are generated test weights, NOT weights from a pretrained model.
They validate key discovery, tensor loading, layout conversion and CP analysis.
"""
import os
import tempfile
import unittest
import numpy as np
from safetensors.numpy import save_file
from analyze_real_moe_checkpoint import (
    balanced_three_factors, matrix_to_six_axis, six_axis_to_matrix,
    discover_expert_keys, run,
)

class SafetensorsIntegrationTests(unittest.TestCase):
    def test_actual_expert_dimension_layout_roundtrips(self):
        for shape in ((768,384),(384,768),(64,32),(7,11)):
            w=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)
            tensor,_,_=matrix_to_six_axis(w)
            np.testing.assert_array_equal(six_axis_to_matrix(tensor),w)

    def test_factorization_products(self):
        for n in (1,2,3,384,768,1024,1536):
            self.assertEqual(int(np.prod(balanced_three_factors(n))),n)

    def test_generated_safetensors_expert_fixture_end_to_end(self):
        rng=np.random.default_rng(4)
        tensors={}
        for expert in range(2):
            for projection,shape in (("w1",(24,12)),("w2",(12,24)),("w3",(24,12))):
                key=f"model.layers.0.block_sparse_moe.experts.{expert}.{projection}.weight"
                tensors[key]=rng.normal(size=shape).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=os.path.join(directory,"fixture.safetensors")
            save_file(tensors,checkpoint)
            found=discover_expert_keys(checkpoint)
            self.assertEqual(len(found),6)
            result=run(checkpoint,layer=0,projection="w1",max_experts=2,
                       rank=1,iterations=5,batch=2,repeats=2)
            self.assertEqual(result["selected_experts"],2)
            for row in result["results"]:
                self.assertGreater(row["storage_ratio"],0)
                self.assertTrue(np.isfinite(row["weight_relative_error"]))
                self.assertTrue(np.isfinite(row["random_activation_projection_relative_error"]))

if __name__=="__main__":
    unittest.main()
