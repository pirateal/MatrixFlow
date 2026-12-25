import unittest
import numpy as np
from hf_tucker_4d import matrix_to_4d,reconstruct_tensor,run_case,tucker_apply,tucker_factorize

class HFTucker4DTests(unittest.TestCase):
    def test_two_outer_bases_reconstruct_structured_tensor(self):
        rng=np.random.default_rng(420)
        a=rng.standard_normal((6,2),dtype=np.float32)
        b=rng.standard_normal((5,3),dtype=np.float32)
        g=rng.standard_normal((2,3,2,4),dtype=np.float32)
        t=np.einsum("or,rqcd,iq->oicd",a,g,b,optimize=True)
        ao,go,bi=tucker_factorize(t,2,3)
        np.testing.assert_allclose(reconstruct_tensor(ao,go,bi),t,rtol=2e-5,atol=2e-4)

    def test_factorized_apply_matches_dense_for_structured_tensor(self):
        rng=np.random.default_rng(421)
        a=rng.standard_normal((6,2),dtype=np.float32)
        b=rng.standard_normal((5,3),dtype=np.float32)
        g=rng.standard_normal((2,3,2,4),dtype=np.float32)
        t=np.einsum("or,rqcd,iq->oicd",a,g,b,optimize=True)
        ao,go,bi=tucker_factorize(t,2,3)
        x=rng.standard_normal((7,20),dtype=np.float32)
        w=t.transpose(0,2,1,3).reshape(12,20)
        np.testing.assert_allclose(tucker_apply(ao,go,bi,x,t.shape),x@w.T,rtol=3e-5,atol=3e-4)

    def test_row_major_weight_mapping(self):
        w=np.arange(8*6,dtype=np.float32).reshape(8,6)
        t=matrix_to_4d(w,2,3)
        self.assertEqual(t.shape,(4,2,2,3))
        self.assertEqual(t[2,1,1,2],w[5,5])

    def test_case_reports_costs_and_errors(self):
        rng=np.random.default_rng(422)
        w=rng.standard_normal((8,6),dtype=np.float32)
        r=run_case(w,"synthetic","revision","sha",0,"gate_proj",2,2,0.0,
                   repeats=2,batch_size=3,output_local=2,input_local=2)
        self.assertEqual(r.dense_storage_bits,8*6*16)
        self.assertEqual(r.tensor_shape,(4,3,2,2))
        self.assertEqual(r.dense_multiply_add_ops,2*3*8*6)
        self.assertTrue(np.isfinite(r.output_relative_error))
        self.assertGreater(r.storage_ratio,0)

    def test_invalid_shape_and_ranks(self):
        with self.assertRaises(ValueError): matrix_to_4d(np.zeros((7,6)),2,2)
        with self.assertRaises(ValueError): tucker_factorize(np.zeros((3,2,2,2)),4,1)

if __name__=="__main__":
    unittest.main(verbosity=2)
