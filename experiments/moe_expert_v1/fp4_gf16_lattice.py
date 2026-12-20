"""Native 4-bit finite-field operators for MatrixFlow symbol lattices.

The 0..15 values are GF(16) symbols, not floating-point FP4 and not signed
INT4. Addition is XOR; multiplication uses GF(2)[x]/(x^4+x+1).
This is an exact symbol-domain operator, not a replacement for real-valued GEMM.
"""
from __future__ import annotations

import torch


def _validate_symbols(x: torch.Tensor, name: str = "symbols") -> None:
    if not isinstance(x, torch.Tensor) or x.dtype not in (
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
    ):
        raise ValueError(f"{name} must be an integer torch tensor")
    if x.numel() and (int(x.min()) < 0 or int(x.max()) > 15):
        raise ValueError(f"{name} must contain only values 0..15")


def gf16_multiply_scalar(a: int, b: int) -> int:
    """Multiply two GF(16) symbols using polynomial x^4+x+1 (0x13)."""
    if not (0 <= a <= 15 and 0 <= b <= 15):
        raise ValueError("GF(16) operands must be in 0..15")
    result = 0
    aa, bb = a, b
    for _ in range(4):
        if bb & 1:
            result ^= aa
        bb >>= 1
        carry = aa & 0x8
        aa = (aa << 1) & 0xF
        if carry:
            aa ^= 0x3
    return result


def multiplication_table(device: torch.device | str = "cpu") -> torch.Tensor:
    """Return the exact 16x16 GF(16) multiplication lookup table."""
    return torch.tensor(
        [[gf16_multiply_scalar(a, b) for b in range(16)] for a in range(16)],
        dtype=torch.uint8, device=device
    )


def gf16_matvec(weights: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Batched GF(16) matrix-vector products.

    weights: [out_features, in_features]
    vectors: [batch, in_features]
    result:  [batch, out_features]

    The contraction is XOR(sum) of GF(16) products. This is deliberately
    different from an integer or floating-point dot product.
    """
    _validate_symbols(weights, "weights")
    _validate_symbols(vectors, "vectors")
    if weights.ndim != 2 or vectors.ndim != 2:
        raise ValueError("weights and vectors must both be rank-2")
    if weights.shape[1] != vectors.shape[1]:
        raise ValueError("input feature dimensions must match")
    table = multiplication_table(weights.device)
    w = weights.to(torch.long)
    x = vectors.to(device=weights.device, dtype=torch.long)
    products = table[w.unsqueeze(0), x.unsqueeze(1)]
    # XOR reduction is the additive operation in this field.
    result = torch.zeros(products.shape[:2], dtype=torch.uint8, device=weights.device)
    for k in range(products.shape[2]):
        result ^= products[:, :, k]
    return result



def gf16_matvec_streaming(weights: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Memory-bounded GF(16) contraction without a [batch,out,in] product tensor.

    This is a reference schedule: it trades a feature loop for lower temporary
    memory. It is intended to test the lattice dataflow, not promise speed.
    """
    _validate_symbols(weights, "weights")
    _validate_symbols(vectors, "vectors")
    if weights.ndim != 2 or vectors.ndim != 2:
        raise ValueError("weights and vectors must both be rank-2")
    if weights.shape[1] != vectors.shape[1]:
        raise ValueError("input feature dimensions must match")
    table = multiplication_table(weights.device)
    w = weights.to(torch.long)
    x = vectors.to(device=weights.device, dtype=torch.long)
    result = torch.zeros((vectors.shape[0], weights.shape[0]),
                         dtype=torch.uint8, device=weights.device)
    # Each iteration forms only [batch,out] products, then folds them into
    # the output state. This is analogous to a streaming lattice contraction.
    for k in range(weights.shape[1]):
        products = table[w[:, k].unsqueeze(0), x[:, k].unsqueeze(1)]
        result ^= products
    return result

def apply_symbol_lut(states: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Apply a 16-entry nonlinear activation/transition table elementwise."""
    _validate_symbols(states)
    _validate_symbols(lut, "lut")
    if lut.ndim != 1 or lut.numel() != 16:
        raise ValueError("lut must be a one-dimensional table of 16 symbols")
    return lut.to(states.device, dtype=torch.uint8)[states.to(torch.long)]


def pack_nibbles(states: torch.Tensor) -> torch.Tensor:
    """Pack two symbols per byte, lower-index symbol in low nibble."""
    _validate_symbols(states)
    flat = states.reshape(-1).to(torch.uint8)
    if flat.numel() & 1:
        flat = torch.cat((flat, torch.zeros(1, dtype=torch.uint8, device=flat.device)))
    return flat[0::2] | (flat[1::2] << 4)


def unpack_nibbles(packed: torch.Tensor, count: int) -> torch.Tensor:
    """Unpack count symbols from a one-dimensional uint8 byte array."""
    if packed.dtype != torch.uint8 or packed.ndim != 1:
        raise ValueError("packed must be a one-dimensional uint8 tensor")
    if count < 0 or count > 2 * packed.numel():
        raise ValueError("count exceeds packed capacity")
    out = torch.empty(2 * packed.numel(), dtype=torch.uint8, device=packed.device)
    out[0::2] = packed & 0x0F
    out[1::2] = packed >> 4
    return out[:count]
