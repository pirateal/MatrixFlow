import numpy as np
import pytest
from MatrixFlowResearch.codec import bytes_to_dna,dna_to_bytes,pack_nibbles,unpack_nibbles,xor_parity_encode,xor_parity_recover
from MatrixFlowResearch.experiments import run_controller,run_dna,run_holographic,run_lattice,run_logic
def test_64_cube_fp4_pack_round_trip():
    cube=np.random.default_rng(1).integers(0,16,(64,64,64),dtype=np.uint8)
    assert np.array_equal(unpack_nibbles(pack_nibbles(cube),cube.size).reshape(cube.shape),cube)
    assert len(pack_nibbles(cube))==cube.size//2
def test_nibble_codec_rejects_out_of_range():
    with pytest.raises(ValueError): pack_nibbles(np.array([0,16],dtype=np.uint8))
def test_dna_round_trip():
    payload=bytes(range(256)); assert dna_to_bytes(bytes_to_dna(payload))==payload
def test_dna_rejects_invalid_symbols():
    with pytest.raises(ValueError): dna_to_bytes("ACGX")
def test_xor_recovers_any_single_shard():
    payload=bytes(range(251))*3; shards,length=xor_parity_encode(payload,3)
    for missing in range(4):
        damaged=list(shards); damaged[missing]=None
        assert xor_parity_recover(damaged,length)==payload
def test_xor_rejects_two_erasures():
    shards,length=xor_parity_encode(b"hello world"); shards[0]=None; shards[2]=None
    with pytest.raises(ValueError): xor_parity_recover(shards,length)
def test_logic_exhaustively_checks_fp4():
    assert run_logic()["input_combinations"]==256
def test_lattice_experiment():
    assert run_lattice()["raw_bytes"]==131072
def test_holographic_experiment():
    assert run_holographic()["recovered_exactly"]
def test_dna_experiment():
    assert run_dna()["exact"]
def test_controller_integration():
    assert run_controller()["exact"]
