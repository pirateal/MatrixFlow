import unittest
from matrixflow_recurrent_lattice_scaling import RecurrentLattice, seeded

class ScalingTests(unittest.TestCase):
    def test_supported_layer_counts_and_processing_scale(self):
        for n in (1,2,4):
            with self.subTest(layers=n):
                m=seeded(n); metrics=m.step()
                self.assertEqual(metrics.dot_products,16*n)
                self.assertEqual(metrics.active_products,160*n)
                self.assertEqual(metrics.state_values_written,16*n)
                self.assertEqual(metrics.external_intermediate_reads,0)
                self.assertEqual(len(m.states),n)
                self.assertTrue(all(len(s)==16 for s in m.states))
    def test_all_layers_change_and_remain_fp4(self):
        for n in (1,2,4):
            with self.subTest(layers=n):
                m=seeded(n); before=[tuple(s) for s in m.states]
                m.run(8)
                self.assertTrue(all(0<=v<16 for s in m.states for v in s))
                self.assertEqual(m.steps_completed,8)
                self.assertNotEqual([tuple(s) for s in m.states],before)
    def test_rejects_invalid_shapes_and_counts(self):
        with self.assertRaises(ValueError): RecurrentLattice([[0]*16]*3)
        with self.assertRaises(ValueError): RecurrentLattice([[0]*15])
        with self.assertRaises(ValueError): seeded(3)
        with self.assertRaises(ValueError): seeded(8).run(0)

if __name__=="__main__": unittest.main()
