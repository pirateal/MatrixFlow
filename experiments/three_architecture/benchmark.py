#!/usr/bin/env python3
"""Three equivalent MatrixFlow computer representations; deterministic correctness + compact benchmark."""
from __future__ import annotations
import argparse
import json
import platform
import statistics
import struct
import sys
import time
import zlib

MASK = 0xFF
PROGRAM = [
    ("LOADI", 0, 0x2D),
    ("LOADI", 1, 0x13),
    ("ADD", 2, 0, 1),
    ("XOR", 3, 2, 0),
    ("STORE", 42, 3),
    ("LOAD", 4, 42),
    ("ADD", 5, 4, 1),
    ("CMP", 6, 5, 5),
    ("JNZ", 6, 10),
    ("LOADI", 7, 0xEE),  # skipped by the taken branch
    ("HALT",),
]
NOT_TAKEN_PROGRAM = [
    ("LOADI", 0, 0),
    ("JNZ", 0, 3),
    ("LOADI", 1, 0x5A),
    ("HALT",),
]
LANE_ADD_PROGRAM = [("ADD4", 2, 3, 0, 1)]
VECTOR_ADD_PROGRAM = [("VADD4", 0, 1, 2, 3, 4)]
VECTOR_N = 64

def initialise_vector_workload(cpu):
    for i in range(VECTOR_N):
        cpu.write(i, (i * 37 + 0xAB) & 255)
        cpu.write(64 + i, (i * 91 + 0x23) & 255)
    for register, value in enumerate((128, 192, 0, 64, VECTOR_N)):
        cpu.setreg(register, value)

class FP4Computer:
    name = "fp4"
    def __init__(self):
        # Two 4-bit FP4 nodes per byte; registers and RAM are packed nibble planes.
        self.reg_nibbles = bytearray(8)
        self.ram_nibbles = bytearray(256)
    @staticmethod
    def _get(buf, index):
        value = buf[index >> 1]
        return (value >> 4) & 15 if index & 1 else value & 15
    @staticmethod
    def _set(buf, index, value):
        p = index >> 1
        value &= 15
        if index & 1:
            buf[p] = (buf[p] & 15) | (value << 4)
        else:
            buf[p] = (buf[p] & 240) | value
    def getreg(self, i):
        return self._get(self.reg_nibbles, 2*i) | (self._get(self.reg_nibbles, 2*i+1) << 4)
    def setreg(self, i, value):
        self._set(self.reg_nibbles, 2*i, value)
        self._set(self.reg_nibbles, 2*i+1, value >> 4)
    def read(self, address):
        return self._get(self.ram_nibbles, 2*address) | (self._get(self.ram_nibbles, 2*address+1) << 4)
    def write(self, address, value):
        self._set(self.ram_nibbles, 2*address, value)
        self._set(self.ram_nibbles, 2*address+1, value >> 4)
    def add8(self, a, b):
        lo = self._get(bytearray([a & 15]), 0) + self._get(bytearray([b & 15]), 0)
        hi = (a >> 4) + (b >> 4) + (lo >> 4)
        return ((hi & 15) << 4) | (lo & 15)
    def snapshot(self):
        return [self.getreg(i) for i in range(8)], bytes(self.read(i) for i in range(256))
    def load_snapshot(self, regs, memory):
        for i, value in enumerate(regs): self.setreg(i, value)
        for i, value in enumerate(memory): self.write(i, value)

class HexMatrixComputer:
    name = "hex"
    def __init__(self):
        # A 4x4 matrix of hexadecimal digit-cells stores eight 8-bit registers.
        # A 16x16 address matrix stores the 256 byte-addressed memory words.
        self.reg_hex = [[0 for _ in range(4)] for _ in range(4)]
        self.ram_hex = [[0 for _ in range(16)] for _ in range(16)]
    def _reg_cell(self, flat):
        return divmod(flat, 4)
    def getreg(self, i):
        a = self.reg_hex[self._reg_cell(2*i)[0]][self._reg_cell(2*i)[1]]
        b = self.reg_hex[self._reg_cell(2*i+1)[0]][self._reg_cell(2*i+1)[1]]
        return a | (b << 4)
    def setreg(self, i, value):
        r,c = self._reg_cell(2*i); self.reg_hex[r][c] = value & 15
        r,c = self._reg_cell(2*i+1); self.reg_hex[r][c] = (value >> 4) & 15
    def read(self, address):
        return self.ram_hex[address >> 4][address & 15]
    def write(self, address, value):
        self.ram_hex[address >> 4][address & 15] = value & 255
    def add8(self, a, b):
        # Hex-cell carry propagation: low hexadecimal cell feeds high cell.
        low = (a & 15) + (b & 15)
        high = ((a >> 4) & 15) + ((b >> 4) & 15) + (low // 16)
        return ((high % 16) << 4) | (low % 16)
    def snapshot(self):
        return [self.getreg(i) for i in range(8)], bytes(self.read(i) for i in range(256))
    def load_snapshot(self, regs, memory):
        for i, value in enumerate(regs): self.setreg(i, value)
        for i, value in enumerate(memory): self.write(i, value)

class MultidimensionalComputer:
    name = "multidimensional"
    def __init__(self):
        # Register plane: 2x2x4 nibble tensor. RAM plane: 2x16x16 nibble tensor.
        self.reg_tensor = [[[0 for _ in range(4)] for _ in range(2)] for _ in range(2)]
        self.ram_tensor = [[[0 for _ in range(16)] for _ in range(16)] for _ in range(2)]
    @staticmethod
    def _coords(index, rows, cols):
        return index // (rows*cols), (index // cols) % rows, index % cols
    def _reg_get_nibble(self, index):
        d,r,c = self._coords(index, 2, 4)
        return self.reg_tensor[d][r][c]
    def _reg_set_nibble(self, index, value):
        d,r,c = self._coords(index, 2, 4)
        self.reg_tensor[d][r][c] = value & 15
    def getreg(self, i):
        return self._reg_get_nibble(2*i) | (self._reg_get_nibble(2*i+1) << 4)
    def setreg(self, i, value):
        self._reg_set_nibble(2*i, value)
        self._reg_set_nibble(2*i+1, value >> 4)
    def read(self, address):
        d,r,c = self._coords(2*address, 16, 16)
        lo = self.ram_tensor[d][r][c]
        d,r,c = self._coords(2*address+1, 16, 16)
        hi = self.ram_tensor[d][r][c]
        return lo | (hi << 4)
    def write(self, address, value):
        d,r,c = self._coords(2*address, 16, 16)
        self.ram_tensor[d][r][c] = value & 15
        d,r,c = self._coords(2*address+1, 16, 16)
        self.ram_tensor[d][r][c] = (value >> 4) & 15
    def add8(self, a, b):
        # Two nibble planes; carry is propagated between tensor coordinates.
        low_sum = (a & 15) + (b & 15)
        carry = low_sum >> 4
        high_sum = (a >> 4) + (b >> 4) + carry
        return ((high_sum & 15) << 4) | (low_sum & 15)
    def snapshot(self):
        return [self.getreg(i) for i in range(8)], bytes(self.read(i) for i in range(256))
    def load_snapshot(self, regs, memory):
        for i, value in enumerate(regs): self.setreg(i, value)
        for i, value in enumerate(memory): self.write(i, value)

def add4_independent_lanes(a, b):
    low = (a & 15) + (b & 15)
    high = ((a >> 4) & 15) + ((b >> 4) & 15)
    result = ((high & 15) << 4) | (low & 15)
    flags = (low >> 4) | ((high >> 4) << 1)
    return result, flags

def execute(cpu, program, repetitions=1):
    executed = 0
    for _ in range(repetitions):
        pc = 0
        while pc < len(program):
            ins = program[pc]
            op = ins[0]
            executed += 1
            if op == "LOADI":
                _, dst, value = ins; cpu.setreg(dst, value)
            elif op == "LOAD":
                _, dst, address = ins; cpu.setreg(dst, cpu.read(address))
            elif op == "STORE":
                _, address, src = ins; cpu.write(address, cpu.getreg(src))
            elif op == "ADD":
                _, dst, a, b = ins; cpu.setreg(dst, cpu.add8(cpu.getreg(a), cpu.getreg(b)))
            elif op == "ADD4":
                _, dst_sum, dst_flags, a, b = ins
                result, flags = add4_independent_lanes(cpu.getreg(a), cpu.getreg(b))
                cpu.setreg(dst_sum, result)
                cpu.setreg(dst_flags, flags)
            elif op == "VADD4":
                _, dst_sum, dst_flags, src_a, src_b, length_reg = ins
                dst_sum_base = cpu.getreg(dst_sum)
                dst_flags_base = cpu.getreg(dst_flags)
                src_a_base = cpu.getreg(src_a)
                src_b_base = cpu.getreg(src_b)
                length = cpu.getreg(length_reg)
                for i in range(length):
                    result, flags = add4_independent_lanes(
                        cpu.read((src_a_base + i) & 255),
                        cpu.read((src_b_base + i) & 255))
                    cpu.write((dst_sum_base + i) & 255, result)
                    cpu.write((dst_flags_base + i) & 255, flags)
            elif op == "XOR":
                _, dst, a, b = ins; cpu.setreg(dst, cpu.getreg(a) ^ cpu.getreg(b))
            elif op == "CMP":
                _, dst, a, b = ins; cpu.setreg(dst, int(cpu.getreg(a) == cpu.getreg(b)))
            elif op == "JNZ":
                _, src, target = ins
                if cpu.getreg(src) != 0:
                    pc = target
                    continue
            elif op == "HALT":
                break
            else:
                raise ValueError("unknown opcode: " + str(op))
            pc += 1
    return executed

def deep_size(obj, seen=None):
    if seen is None: seen = set()
    oid = id(obj)
    if oid in seen: return 0
    seen.add(oid)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k, seen) + deep_size(v, seen) for k,v in obj.items())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        size += sum(deep_size(v, seen) for v in obj)
    elif hasattr(obj, "__dict__"):
        size += deep_size(vars(obj), seen)
    return size

def packet_encode(cpu, architecture_id):
    regs, memory = cpu.snapshot()
    payload = bytes(regs) + memory
    header = struct.pack("<4sBB", b"MF3A", 1, architecture_id)
    body = header + payload
    return body + struct.pack("<I", zlib.crc32(body) & 0xffffffff)

def packet_decode(packet):
    if len(packet) != 4 + 2 + 8 + 256 + 4:
        raise ValueError("invalid packet length")
    body, checksum = packet[:-4], struct.unpack("<I", packet[-4:])[0]
    if zlib.crc32(body) & 0xffffffff != checksum:
        raise ValueError("packet checksum mismatch")
    magic, version, source = struct.unpack("<4sBB", body[:6])
    if magic != b"MF3A" or version != 1:
        raise ValueError("unsupported MatrixFlow packet")
    return source, list(body[6:14]), body[14:270]

def verify():
    constructors = [FP4Computer, HexMatrixComputer, MultidimensionalComputer]
    snapshots = []
    for cls in constructors:
        cpu = cls()
        count = execute(cpu, PROGRAM)
        regs, memory = cpu.snapshot()
        assert count == 10, (cls.name, count)
        assert regs[2] == 0x40 and regs[3] == 0x6D
        assert memory[42] == 0x6D and regs[4] == 0x6D and regs[5] == 0x80
        assert regs[6] == 1 and regs[7] == 0
        # Explicitly exercise the not-taken branch path too.
        execute(cpu, NOT_TAKEN_PROGRAM)
        regs, _ = cpu.snapshot()
        assert regs[1] == 0x5A, (cls.name, regs)
        # Exhaustively validate the new independent-FP4-lane instruction.
        for a in range(256):
            for b in range(256):
                cpu.setreg(0, a)
                cpu.setreg(1, b)
                assert execute(cpu, LANE_ADD_PROGRAM) == 1
                expected_sum, expected_flags = add4_independent_lanes(a, b)
                assert cpu.getreg(2) == expected_sum
                assert cpu.getreg(3) == expected_flags and (expected_flags & 0xFC) == 0
        initialise_vector_workload(cpu)
        assert execute(cpu, VECTOR_ADD_PROGRAM) == 1
        for i in range(VECTOR_N):
            av = (i * 37 + 0xAB) & 255
            bv = (i * 91 + 0x23) & 255
            expected_sum, expected_flags = add4_independent_lanes(av, bv)
            assert cpu.read(128 + i) == expected_sum
            assert cpu.read(192 + i) == expected_flags
        regs, memory = cpu.snapshot()
        snapshots.append((regs, memory))
    assert snapshots[0] == snapshots[1] == snapshots[2], "architecture state mismatch"
    # Cross-representation communication: FP4 -> hex -> multidimensional -> FP4.
    nodes = [FP4Computer(), HexMatrixComputer(), MultidimensionalComputer()]
    regs, memory = snapshots[0]
    nodes[0].load_snapshot(regs, memory)
    for hop, target in enumerate((nodes[1], nodes[2], nodes[0]), start=1):
        packet = packet_encode(nodes[hop-1], hop-1)
        source, packet_regs, packet_memory = packet_decode(packet)
        assert source == hop-1
        target.load_snapshot(packet_regs, packet_memory)
        assert target.snapshot() == (packet_regs, packet_memory)
    return {"status":"passed", "architectures":["fp4","hex","multidimensional"],
            "program_instructions":10, "branch_paths":["taken","not_taken"],
            "cross_architecture_hops":3, "packet_bytes":len(packet_encode(nodes[0],0)),
            "fp4_lane_exhaustive_pairs":65536, "vadd4_vector_length":VECTOR_N,
            "vadd4_vector_test":"passed"}

def benchmark(cls, iterations, repeats):
    rates = []
    instruction_counts = []
    for _ in range(repeats):
        cpu = cls()
        start = time.perf_counter()
        count = execute(cpu, PROGRAM, iterations)
        elapsed = time.perf_counter() - start
        rates.append(count / elapsed if elapsed else 0.0)
        instruction_counts.append(count)
    cpu = cls()
    working_set = deep_size(cpu)
    return {"architecture":cls.name, "instructions":instruction_counts[-1],
            "median_instructions_per_second":round(statistics.median(rates),2),
            "median_programs_per_second":round(statistics.median(rates)/10,2),
            "representation_bytes_python_estimate":working_set,
            "median_seconds_per_run":round(statistics.median([c/r for c,r in zip(instruction_counts,rates)]),6)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=12000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1:
        parser.error("iterations and repeats must be positive")
    correctness = verify()
    results = {"schema":"matrixflow-three-architecture-v1",
        "platform":{"system":platform.system(),"release":platform.release(),
                    "machine":platform.machine(),"processor":platform.processor(),
                    "python":platform.python_version(),"logical_cpus":__import__("os").cpu_count()},
        "configuration":{"iterations":args.iterations,"repeats":args.repeats},
        "correctness":correctness,
        "benchmarks":[benchmark(cls,args.iterations,args.repeats)
                      for cls in (FP4Computer,HexMatrixComputer,MultidimensionalComputer)]}
    print(json.dumps(results,indent=2))
    if args.json_out:
        with open(args.json_out,"w",encoding="utf-8") as f:
            json.dump(results,f,indent=2)

if __name__ == "__main__":
    main()
