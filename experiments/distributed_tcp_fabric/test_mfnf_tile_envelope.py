import struct, unittest
from mf_tcp_protocol import PEER_DATA, ACK, Frame, recv_frame_python, send_frame_python
from mfnf_tile_envelope import MAX_HEADER_BYTES, TileEnvelope, TileEnvelopeError, from_mf4_frame, to_mf4_frame

def sample(**changes):
    values = dict(session_id="run-20261227-a1", task_id="gemm-0007",
        source_worker="worker-0", destination_worker="worker-2", sequence=42,
        tensor_id="layer-12.weight", tile_index=(3,1,0), dtype="int4",
        shape=(32,32,64), payload=bytes((i*19+7)&255 for i in range(4096)))
    values.update(changes)
    return TileEnvelope(**values)

class TileEnvelopeTests(unittest.TestCase):
    def test_encode_decode_exact_payload_and_metadata(self):
        self.assertEqual(TileEnvelope.decode(sample().encode()), sample())
    def test_mf4_frame_adapter_round_trip_over_socketpair(self):
        import socket
        left,right=socket.socketpair()
        try:
            send_frame_python(left,to_mf4_frame(sample(),7))
            self.assertEqual(from_mf4_frame(recv_frame_python(right),7),sample())
        finally:
            left.close(); right.close()
    def test_rejects_wrong_frame_type(self):
        with self.assertRaises(TileEnvelopeError): from_mf4_frame(Frame(ACK,7,42,sample().encode()))
    def test_rejects_peer_identity_mismatch(self):
        with self.assertRaises(TileEnvelopeError): from_mf4_frame(to_mf4_frame(sample(),7),8)
    def test_rejects_sequence_mismatch(self):
        f=to_mf4_frame(sample(),7); f=Frame(f.frame_type,f.peer_id,f.sequence+1,f.payload)
        with self.assertRaises(TileEnvelopeError): from_mf4_frame(f)
    def test_rejects_payload_tampering(self):
        raw=bytearray(sample().encode()); raw[-1]^=0x80
        with self.assertRaises(TileEnvelopeError): TileEnvelope.decode(raw)
    def test_rejects_payload_length_mismatch(self):
        with self.assertRaises(TileEnvelopeError): TileEnvelope.decode(sample().encode()+b"x")
    def test_rejects_unsupported_version(self):
        raw=sample().encode(); n=struct.unpack_from("!I",raw)[0]
        header=raw[4:4+n].decode().replace('"version":1','"version":99').encode()
        raw=struct.pack("!I",len(header))+header+raw[4+n:]
        with self.assertRaises(TileEnvelopeError): TileEnvelope.decode(raw)
    def test_rejects_dimension_mismatch(self):
        with self.assertRaises(TileEnvelopeError): sample(tile_index=(1,2)).encode()
    def test_rejects_same_source_and_destination(self):
        with self.assertRaises(TileEnvelopeError): sample(destination_worker="worker-0").encode()
    def test_rejects_bad_identifier(self):
        with self.assertRaises(TileEnvelopeError): sample(task_id="../outside").encode()
    def test_rejects_invalid_dtype(self):
        with self.assertRaises(TileEnvelopeError): sample(dtype="float128").encode()
    def test_rejects_truncated_prefix_and_header(self):
        with self.assertRaises(TileEnvelopeError): TileEnvelope.decode(b"\x00\x00")
        with self.assertRaises(TileEnvelopeError): TileEnvelope.decode(struct.pack("!I",12)+b"{}")
    def test_rejects_oversized_header_before_json_parse(self):
        with self.assertRaises(TileEnvelopeError): TileEnvelope.decode(struct.pack("!I",MAX_HEADER_BYTES+1))

if __name__ == "__main__": unittest.main(verbosity=2)
