"""CuPy RawKernel backend for MatrixFlow packed signed-INT4 single-token GEMV.

The kernel consumes the existing PackedInt4Weights layout directly:
  packed: [out_features, in_features // 2], uint8
  scales: [out_features, in_features // group_size], float16

One warp computes one output row. Each lane reads packed bytes in a
coalesced pattern, sign-extends both nibbles, multiplies two activations,
reduces the group partial sum, applies that row/group scale, and accumulates
in FP32. No full dequantized weight matrix is created.

This is a first CUDA prototype, not a fused whole-MoE/FFN kernel.
"""
from __future__ import annotations

from functools import lru_cache

import torch


def _load_cupy():
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError(
            "CuPy is required for the MatrixFlow RawKernel backend. "
            "Install a CuPy wheel compatible with your CUDA runtime."
        ) from exc
    return cp


def _to_cupy(cp, tensor: torch.Tensor):
    """Create a zero-copy CuPy view using DLPack (with old-CuPy fallback)."""
    if hasattr(cp, "from_dlpack"):
        try:
            return cp.from_dlpack(tensor)
        except (TypeError, AttributeError):
            pass
    return cp.fromDlpack(torch.utils.dlpack.to_dlpack(tensor))


def _kernel_source(input_dtype: torch.dtype) -> str:
    if input_dtype == torch.float16:
        header = "#include <cuda_fp16.h>"
        x_type = "const half*"
        x_load = "__half2float(x[index])"
    elif input_dtype == torch.float32:
        header = "#include <cuda_fp16.h>"
        x_type = "const float*"
        x_load = "x[index]"
    else:
        raise TypeError("inputs must use torch.float16 or torch.float32")

    return f"""
{header}
extern "C" __global__
void matrixflow_int4_gemv(
    const unsigned char* __restrict__ packed,
    const half* __restrict__ scales,
    {x_type} __restrict__ x,
    float* __restrict__ y,
    const int out_features,
    const int in_features,
    const int group_size)
{{
    // Four independent warps per CTA; one warp owns one output row.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= out_features) return;

    const int groups = in_features / group_size;
    const int group_bytes = group_size / 2;
    const int packed_row_start = row * (in_features / 2);
    float output_accumulator = 0.0f;

    for (int group = 0; group < groups; ++group) {{
        const int packed_group_start =
            packed_row_start + group * group_bytes;
        const int input_group_start = group * group_size;
        float lane_sum = 0.0f;

        // Each lane handles byte indices lane, lane+32, lane+64, ...
        // Each byte contains two signed four-bit weights.
        for (int byte_index = lane;
             byte_index < group_bytes;
             byte_index += 32) {{
            const unsigned char value = packed[packed_group_start + byte_index];

            int q0 = (int)(value & 0x0f);
            int q1 = (int)((value >> 4) & 0x0f);
            q0 = (q0 >= 8) ? (q0 - 16) : q0;
            q1 = (q1 >= 8) ? (q1 - 16) : q1;

            const int input_index = input_group_start + 2 * byte_index;
            const float x0 = {x_load.replace("index", "input_index")};
            const float x1 = {x_load.replace("index", "input_index + 1")};
            lane_sum += (float)q0 * x0 + (float)q1 * x1;
        }}

        // Warp-wide sum. Every lane in this warp reaches every shuffle.
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {{
            lane_sum += __shfl_down_sync(0xffffffff, lane_sum, offset);
        }}

        if (lane == 0) {{
            const float scale = __half2float(
                scales[row * groups + group]);
            output_accumulator += lane_sum * scale;
        }}
    }}

    if (lane == 0) {{
        y[row] = output_accumulator;
    }}
}}
"""


@lru_cache(maxsize=2)
def _get_kernel(input_dtype: torch.dtype):
    cp = _load_cupy()
    return cp.RawKernel(
        _kernel_source(input_dtype),
        "matrixflow_int4_gemv",
        options=("--std=c++14",),
    )


def packed_int4_gemv_cuda(inputs: torch.Tensor, packed_weights) -> torch.Tensor:
    """Run one packed INT4 matrix-vector projection on the current CUDA stream.

    Args:
        inputs: CUDA vector [in_features], float16 or float32.
        packed_weights: MatrixFlow PackedInt4Weights from matrixflow_int4.py.

    Returns:
        CUDA float32 vector [out_features].

    DLPack is used for zero-copy tensor views. The kernel reads packed INT4
    weights and FP16 scales directly; only the output vector is allocated.
    """
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor")
    if inputs.ndim != 1:
        raise ValueError("inputs must be a single vector [in_features]")
    if inputs.dtype not in (torch.float16, torch.float32):
        raise TypeError("inputs must use torch.float16 or torch.float32")
    if not inputs.is_cuda:
        raise ValueError("inputs must be a CUDA tensor")

    packed = packed_weights.packed
    scales = packed_weights.scales
    if packed.dtype != torch.uint8 or packed.ndim != 2:
        raise TypeError("packed weights must be rank-2 torch.uint8")
    if scales.dtype != torch.float16 or scales.ndim != 2:
        raise TypeError("scales must be rank-2 torch.float16")
    if not packed.is_cuda or not scales.is_cuda:
        raise ValueError("packed weights and scales must be CUDA tensors")
    if packed.device != inputs.device or scales.device != inputs.device:
        raise ValueError("inputs, packed weights, and scales must share a CUDA device")

    out_features, in_features = packed_weights.shape
    group_size = int(packed_weights.group_size)
    if group_size <= 0 or group_size % 2:
        raise ValueError("group_size must be a positive even number")
    if in_features % group_size:
        raise ValueError("in_features must be divisible by group_size")
    if inputs.numel() != in_features:
        raise ValueError(
            f"input width {inputs.numel()} does not match weight width {in_features}"
        )
    groups = in_features // group_size
    if tuple(packed.shape) != (out_features, in_features // 2):
        raise ValueError("packed tensor shape does not match PackedInt4Weights.shape")
    if tuple(scales.shape) != (out_features, groups):
        raise ValueError("scale tensor shape does not match output/group dimensions")

    cp = _load_cupy()
    x = inputs.contiguous()
    packed = packed.contiguous()
    scales = scales.contiguous()
    output = torch.empty(
        (out_features,), dtype=torch.float32, device=inputs.device
    )

    kernel = _get_kernel(x.dtype)
    threads = 128
    blocks = (out_features + 3) // 4
    torch_stream = torch.cuda.current_stream(inputs.device)
    with cp.cuda.Device(inputs.device.index):
        stream = cp.cuda.ExternalStream(torch_stream.cuda_stream)
        with stream:
            # Import DLPack views on the same stream used to launch the kernel.
            # This preserves producer/consumer ordering without a host sync.
            packed_cp = _to_cupy(cp, packed)
            scales_cp = _to_cupy(cp, scales)
            x_cp = _to_cupy(cp, x)
            output_cp = _to_cupy(cp, output)
            kernel(
                (blocks,),
                (threads,),
                (
                    packed_cp,
                    scales_cp,
                    x_cp,
                    output_cp,
                    out_features,
                    in_features,
                    group_size,
                ),
            )
    return output


def cuda_backend_available() -> bool:
    """Return true only when both PyTorch CUDA and CuPy are available."""
    if not torch.cuda.is_available():
        return False
    try:
        _load_cupy()
    except RuntimeError:
        return False
    return True
