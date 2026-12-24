import random
import unittest
from register_file import MatrixFlowRegisterLattice, RegisterFileReference


class RegisterFileTests(unittest.TestCase):
    def test_initial_state_and_zero_register(self):
        for model in (RegisterFileReference(), MatrixFlowRegisterLattice()):
            self.assertEqual([model.read(i) for i in range(8)], [0] * 8)

    def test_all_addresses_and_data_patterns(self):
        patterns = [0x00, 0xFF, 0x55, 0xAA, 0x01, 0x80, 0x7F]
        ref, lattice = RegisterFileReference(), MatrixFlowRegisterLattice()
        for address in range(8):
            for value in patterns:
                ref.step(write_enable=True, write_address=address, write_data=value)
                lattice.step(write_enable=True, write_address=address, write_data=value)
                self.assertEqual([ref.read(i) for i in range(8)],
                                 [lattice.read(i) for i in range(8)])
        self.assertEqual(ref.read(0), 0)
        self.assertEqual(lattice.read(0), 0)

    def test_random_cycle_by_cycle_equivalence(self):
        rng = random.Random(0x4D465246)
        ref, lattice = RegisterFileReference(), MatrixFlowRegisterLattice()
        for cycle in range(20_000):
            reset = cycle in (0, 777, 12001)
            we = bool(rng.getrandbits(1))
            wa, wd = rng.randrange(8), rng.randrange(256)
            # Read values are observed before the active write edge.
            self.assertEqual([ref.read(i) for i in range(8)],
                             [lattice.read(i) for i in range(8)])
            ref.step(reset=reset, write_enable=we, write_address=wa, write_data=wd)
            lattice.step(reset=reset, write_enable=we, write_address=wa, write_data=wd)
            self.assertEqual([ref.read(i) for i in range(8)],
                             [lattice.read(i) for i in range(8)],
                             f"state mismatch after cycle {cycle}")

    def test_write_zero_is_ignored(self):
        ref, lattice = RegisterFileReference(), MatrixFlowRegisterLattice()
        ref.step(write_enable=True, write_address=0, write_data=0xA5)
        lattice.step(write_enable=True, write_address=0, write_data=0xA5)
        self.assertEqual(ref.read(0), 0)
        self.assertEqual(lattice.read(0), 0)

    def test_invalid_addresses(self):
        for model in (RegisterFileReference(), MatrixFlowRegisterLattice()):
            with self.assertRaises(ValueError):
                model.read(8)
            with self.assertRaises(ValueError):
                model.step(write_enable=True, write_address=-1, write_data=0)


if __name__ == "__main__":
    unittest.main()
