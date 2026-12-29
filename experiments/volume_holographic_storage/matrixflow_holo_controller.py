#!/usr/bin/env python3
"""MatrixFlow FP4 page-address and read-state controller reference model."""
from __future__ import annotations
import hashlib
from enum import IntEnum

XOR_DESCRIPTOR = 0x6
OR_DESCRIPTOR = 0xE

class PageState(IntEnum):
    EMPTY = 0
    WRITTEN = 1
    READ_OK = 2
    CORRECTED = 3
    RETRY = 4
    SUSPECT = 5
    RETIRED = 6

class PageEvent(IntEnum):
    HOLD = 0
    WRITE_OK = 1
    READ_OK = 2
    READ_CORRECTED = 3
    RETRY = 4
    UNCORRECTABLE = 5
    RETIRE = 6

def lut2(descriptor: int, a: int, b: int) -> int:
    """Evaluate a two-input Boolean function using the MatrixFlow LUT2 encoding."""
    if descriptor < 0 or descriptor > 0xF or a not in (0, 1) or b not in (0, 1):
        raise ValueError("invalid LUT2 descriptor or input")
    return (descriptor >> ((a << 1) | b)) & 1

def fp4_equal(a: int, b: int) -> bool:
    """Compare two unsigned FP4 symbols by composing LUT2 XOR and OR."""
    if not (0 <= a <= 15 and 0 <= b <= 15):
        raise ValueError("FP4 symbols must be in the range 0..15")
    mismatch = 0
    for bit in range(4):
        mismatch = lut2(OR_DESCRIPTOR, mismatch,
                        lut2(XOR_DESCRIPTOR, (a >> bit) & 1, (b >> bit) & 1))
    return mismatch == 0

def encode_holo_address(page_id: int) -> tuple[int, int, int, int]:
    """Map a 16-bit page id into four 4-bit MatrixFlow lattice coordinates."""
    if not 0 <= page_id <= 0xFFFF:
        raise ValueError("page_id must fit in four FP4 address coordinates")
    return ((page_id >> 12) & 0xF, (page_id >> 8) & 0xF,
            (page_id >> 4) & 0xF, page_id & 0xF)

def decode_holo_address(address: tuple[int, int, int, int]) -> int:
    if len(address) != 4 or any(not 0 <= x <= 15 for x in address):
        raise ValueError("HoloAddress must contain four FP4 symbols")
    a, b, c, d = address
    return (a << 12) | (b << 8) | (c << 4) | d

def transition(state: int, event: int) -> int:
    """Four-bit page-state transition table used by the digital read head."""
    if not 0 <= state <= 15 or not 0 <= event <= 15:
        raise ValueError("state and event are FP4 symbols")
    if state > int(PageState.RETIRED):
        return int(PageState.SUSPECT)
    if event == PageEvent.HOLD:
        return state
    if event == PageEvent.WRITE_OK:
        return int(PageState.WRITTEN) if state == PageState.EMPTY else int(PageState.SUSPECT)
    if event == PageEvent.READ_OK:
        return int(PageState.READ_OK) if state in (
            PageState.WRITTEN, PageState.RETRY, PageState.READ_OK
        ) else int(PageState.SUSPECT)
    if event == PageEvent.READ_CORRECTED:
        return int(PageState.CORRECTED) if state in (
            PageState.WRITTEN, PageState.RETRY, PageState.READ_OK, PageState.CORRECTED
        ) else int(PageState.SUSPECT)
    if event == PageEvent.RETRY:
        return int(PageState.RETIRED) if state == PageState.RETIRED else int(PageState.RETRY)
    if event == PageEvent.UNCORRECTABLE:
        return int(PageState.RETIRED) if state == PageState.RETIRED else int(PageState.SUSPECT)
    if event == PageEvent.RETIRE:
        return int(PageState.RETIRED)
    return int(PageState.SUSPECT)

def transition_image() -> bytes:
    """Pack all 256 state/event results into the standard 128-byte FP4 LUT image."""
    values = [transition(state, event) for state in range(16) for event in range(16)]
    packed = bytearray(128)
    for i in range(0, 256, 2):
        packed[i // 2] = values[i] | (values[i + 1] << 4)
    return bytes(packed)

def self_test() -> dict:
    for a in range(16):
        for b in range(16):
            assert fp4_equal(a, b) == (a == b)
            for bit_a in (0, 1):
                for bit_b in (0, 1):
                    assert lut2(XOR_DESCRIPTOR, bit_a, bit_b) == (bit_a ^ bit_b)
    for page_id in range(1 << 16):
        assert decode_holo_address(encode_holo_address(page_id)) == page_id
    image = transition_image()
    assert len(image) == 128
    assert transition(PageState.EMPTY, PageEvent.WRITE_OK) == PageState.WRITTEN
    assert transition(PageState.WRITTEN, PageEvent.READ_CORRECTED) == PageState.CORRECTED
    assert transition(PageState.CORRECTED, PageEvent.UNCORRECTABLE) == PageState.SUSPECT
    assert transition(PageState.RETIRED, PageEvent.RETRY) == PageState.RETIRED
    return {
        "lut2_xor_descriptor": XOR_DESCRIPTOR,
        "lut2_or_descriptor": OR_DESCRIPTOR,
        "fp4_symbol_pairs_checked": 256,
        "lut2_input_combinations_checked": 64,
        "four_dimensional_address_space": 65536,
        "addresses_round_tripped": 65536,
        "transition_table_entries": 256,
        "transition_image_bytes": len(image),
        "transition_image_sha256": hashlib.sha256(image).hexdigest(),
        "status_codes": {s.name: int(s) for s in PageState},
        "event_codes": {e.name: int(e) for e in PageEvent},
        "result": "PASS",
    }

if __name__ == "__main__":
    print(self_test())
