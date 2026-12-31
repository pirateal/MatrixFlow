import unittest
from state_models import FP4Layout, HexMatrixLayout, MultidimensionalLayout, Machine

LAYOUTS = (FP4Layout, HexMatrixLayout, MultidimensionalLayout)

class RepresentationContractTests(unittest.TestCase):
    def test_all_byte_values_round_trip_every_register(self):
        for kind in LAYOUTS:
            state=kind()
            for reg in range(8):
                for value in range(256):
                    state.write_reg(reg,value)
                    self.assertEqual(state.read_reg(reg),value,(kind.__name__,reg,value))

    def test_all_byte_values_round_trip_every_memory_address(self):
        for kind in LAYOUTS:
            state=kind()
            for address in range(256):
                for value in range(256):
                    state.write_mem(address,value)
                    self.assertEqual(state.read_mem(address),value,(kind.__name__,address,value))

    def test_common_isa_operations_are_identical(self):
        packets=[]
        for kind in LAYOUTS:
            m=Machine(kind())
            m.load_immediate(0,0x2D); m.load_immediate(1,0x13)
            m.add(2,0,1); m.xor(3,2,0); m.store(42,3); m.load(4,42)
            m.add(5,4,1); m.compare_equal(6,5,5)
            self.assertEqual([m.layout.read_reg(i) for i in range(7)],
                             [0x2D,0x13,0x40,0x6D,0x6D,0x80,1])
            self.assertEqual(m.layout.read_mem(42),0x6D)
            packets.append(m.canonical_packet())
        self.assertEqual(packets[0],packets[1])
        self.assertEqual(packets[1],packets[2])

    def test_all_65536_add4_inputs_match_reference(self):
        for kind in LAYOUTS:
            m=Machine(kind())
            for a in range(256):
                for b in range(256):
                    m.layout.write_reg(0,a); m.layout.write_reg(1,b)
                    m.add4(2,3,0,1)
                    lo,hi=(a&15)+(b&15),(a>>4)+(b>>4)
                    self.assertEqual(m.layout.read_reg(2),((hi&15)<<4)|(lo&15))
                    self.assertEqual(m.layout.read_reg(3),(lo>>4)|((hi>>4)<<1))


    def test_vadd4_vector_memory_semantics_match_reference(self):
        for kind in LAYOUTS:
            m=Machine(kind())
            for i in range(64):
                m.layout.write_mem(i,(i*37+0xAB)&255)
                m.layout.write_mem(64+i,(i*91+0x23)&255)
            m.vadd4(128,192,0,64,64)
            for i in range(64):
                a,b=(i*37+0xAB)&255,(i*91+0x23)&255
                lo,hi=(a&15)+(b&15),(a>>4)+(b>>4)
                self.assertEqual(m.layout.read_mem(128+i),((hi&15)<<4)|(lo&15))
                self.assertEqual(m.layout.read_mem(192+i),(lo>>4)|((hi>>4)<<1))

    def test_conditional_branch_taken_and_not_taken(self):
        for kind in LAYOUTS:
            m=Machine(kind())
            m.layout.write_reg(0,0)
            self.assertIsNone(m.branch_if_nonzero(0,7))
            m.layout.write_reg(0,1)
            self.assertEqual(m.branch_if_nonzero(0,7),7)

    def test_packet_round_trip_across_all_layouts(self):
        src=Machine(HexMatrixLayout())
        for i in range(8): src.layout.write_reg(i,(i*37+11)&255)
        for i in range(256): src.layout.write_mem(i,(i*91+29)&255)
        packet=src.canonical_packet()
        self.assertEqual(len(packet),264)
        for kind in LAYOUTS:
            dst=Machine(kind()); dst.load_packet(packet)
            self.assertEqual(dst.canonical_packet(),packet)

    def test_invalid_indices_and_packet_are_rejected(self):
        state=FP4Layout()
        with self.assertRaises(IndexError): state.read_reg(8)
        with self.assertRaises(IndexError): state.read_mem(256)
        with self.assertRaises(ValueError): Machine(state).load_packet(b"short")

if __name__ == "__main__": unittest.main()
