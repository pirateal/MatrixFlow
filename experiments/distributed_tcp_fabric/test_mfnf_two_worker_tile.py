import hashlib, json, tempfile, unittest
from pathlib import Path
from mfnf_two_worker_tile import A, B, pack_i4, unpack_i4, matmul

class TwoWorkerTileMathTests(unittest.TestCase):
    def test_signed_int4_roundtrip(self):
        values=[-8,-7,-1,0,1,7]
        self.assertEqual(unpack_i4(pack_i4(values), len(values)), values)
    def test_int4_matrix_product(self):
        self.assertEqual(matmul(pack_i4(A+B)), [19,22,43,50])
    def test_payload_is_compact(self):
        self.assertEqual(len(pack_i4(A+B)), 4)
    def test_matrix_result_is_deterministic(self):
        first=matmul(pack_i4(A+B))
        second=matmul(pack_i4(A+B))
        self.assertEqual(first, second)
