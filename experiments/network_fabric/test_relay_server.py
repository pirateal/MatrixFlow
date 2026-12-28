import hashlib
import importlib.util
import pathlib
import unittest

HERE=pathlib.Path(__file__).parent
SPEC=importlib.util.spec_from_file_location("mhrf_relay_server",HERE/"relay_server.py")
server=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)

class RelayProtocolTests(unittest.TestCase):
    def test_valid_sha256_payload(self):
        data=b"matrixflow"*100
        self.assertTrue(server.verify_payload(data,hashlib.sha256(data).hexdigest()))
    def test_corrupt_payload_rejected(self):
        data=b"matrixflow"
        self.assertFalse(server.verify_payload(data,"0"*64))
    def test_oversized_payload_rejected(self):
        data=b"x"*(server.MAX_BYTES+1)
        self.assertFalse(server.verify_payload(data,hashlib.sha256(data).hexdigest()))

if __name__=="__main__": unittest.main()
