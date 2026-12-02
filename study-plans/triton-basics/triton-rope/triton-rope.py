import torch
import triton
import triton.language as tl


@triton.jit
def rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    N, D,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    tiles_d = tl.cdiv(D, 2)
    j = tl.arange(0, BLOCK_SIZE)
    mask = j < tiles_d
    x_even = tl.load(x_ptr + 2 * j + row_idx * D, mask=mask)
    x_odd = tl.load(x_ptr + 2 * j + 1 + row_idx * D, mask=mask)
    cos_theta = tl.load(cos_ptr + row_idx * tiles_d + j, mask=mask)
    sin_theta = tl.load(sin_ptr + row_idx * tiles_d + j, mask=mask)
    out_even = x_even * cos_theta - x_odd * sin_theta
    out_odd = x_even * sin_theta + x_odd * cos_theta

    tl.store(out_ptr + 2 * j + row_idx * D, out_even, mask=mask)
    tl.store(out_ptr +  2 * j + 1 + row_idx * D, out_odd, mask=mask)
        


def solve(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the RoPE kernel: rotate pairs of channels with per-row (cos, sin) tables."""
    N, D = x.shape
    BLOCK_SIZE = 1
    while BLOCK_SIZE < D // 2:
        BLOCK_SIZE *= 2
    if BLOCK_SIZE < 1:
        BLOCK_SIZE = 1
    grid = (N,)
    rope_kernel[grid](x, cos, sin, out, N, D, BLOCK_SIZE=BLOCK_SIZE)