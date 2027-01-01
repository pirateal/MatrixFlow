import hashlib
import pytest
from MatrixLTO.lto_controller import MatrixLTOTape, TapeFormatError, TapeFullError, TapeNotLoadedError


def small_tape():
    tape = MatrixLTOTape(rows=8, columns=8, block_size=16)
    tape.load()
    return tape


def test_matrix_geometry_and_capacity():
    tape = small_tape()
    assert tape.matrix.shape == (8, 8)
    assert tape.matrix.dtype.name == "uint8"
    assert tape.capacity_blocks == 4


def test_requires_load_for_io_and_seek():
    tape = MatrixLTOTape(8, 8, 16)
    with pytest.raises(TapeNotLoadedError): tape.write_block(b"x")
    with pytest.raises(TapeNotLoadedError): tape.read_block()
    with pytest.raises(TapeNotLoadedError): tape.seek(0)
    tape.load()
    tape.unload()
    with pytest.raises(TapeNotLoadedError): tape.rewind()


def test_round_trip_full_and_partial_blocks():
    tape = small_tape()
    payloads = [bytes(range(16)), b"matrix-flow", b"", b"last"]
    for payload in payloads: tape.write_block(payload)
    tape.rewind()
    assert [tape.read_block() for _ in payloads] == payloads


def test_stream_write_and_read_across_blocks():
    tape = small_tape()
    data = bytes(range(53))
    assert tape.write(data) == 4
    tape.rewind()
    assert tape.read(4) == data
    assert tape.read(2) == b""


def test_capacity_exhaustion_is_explicit():
    tape = small_tape()
    tape.write(b"x" * 64)
    with pytest.raises(TapeFullError): tape.write_block(b"overflow")


def test_payload_larger_than_block_rejected():
    with pytest.raises(ValueError): small_tape().write_block(b"x" * 17)


def test_seek_bounds_and_type():
    tape = small_tape()
    tape.seek(tape.capacity_blocks)
    with pytest.raises(IndexError): tape.seek(tape.capacity_blocks + 1)
    with pytest.raises(IndexError): tape.seek(-1)
    with pytest.raises(TypeError): tape.seek(1.5)


def test_unwritten_block_is_eof():
    with pytest.raises(EOFError): small_tape().read_block()


def test_overwrite_after_seek():
    tape = small_tape()
    tape.write(b"first")
    tape.seek(0)
    tape.write_block(b"other")
    tape.seek(0)
    assert tape.read_block() == b"other"


def test_save_and_reload_image(tmp_path):
    tape = small_tape()
    data = b"durable matrix tape image"
    tape.write(data)
    image = tmp_path / "tape.mflto"
    tape.save_image(image)
    restored = MatrixLTOTape.load_image(image)
    assert restored.matrix.shape == tape.matrix.shape
    assert restored.position == tape.position
    assert restored.written_blocks == tape.written_blocks
    restored.load()
    restored.rewind()
    assert restored.read(4) == data


def test_corruption_detected_on_read():
    tape = small_tape()
    tape.write_block(b"checksum")
    tape.matrix.reshape(-1)[0] ^= 1
    tape.rewind()
    with pytest.raises(TapeFormatError): tape.read_block()


def test_invalid_image_magic(tmp_path):
    image = tmp_path / "bad.mflto"
    image.write_bytes(b"not a tape")
    with pytest.raises(TapeFormatError): MatrixLTOTape.load_image(image)


def test_geometry_must_align_to_block_size():
    with pytest.raises(ValueError): MatrixLTOTape(rows=3, columns=3, block_size=4)


def test_usage_accounting():
    tape = small_tape()
    tape.write_block(b"abc")
    tape.write_block(b"12345")
    assert tape.written_blocks == 2
    assert tape.used_bytes == 8


def test_checksum_is_sha256_of_exact_payload():
    tape = small_tape()
    tape.write_block(b"abc")
    assert tape._checksums[0] == hashlib.sha256(b"abc").hexdigest()


def test_unload_does_not_destroy_medium():
    tape = small_tape()
    tape.write_block(b"kept")
    tape.unload()
    tape.load()
    tape.seek(0)
    assert tape.read_block() == b"kept"


def test_read_count_validation():
    with pytest.raises(ValueError): small_tape().read(-1)
