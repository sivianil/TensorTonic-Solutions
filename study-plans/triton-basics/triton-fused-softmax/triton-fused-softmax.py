import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, x_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    col_offs = tl.arange(0, BLOCK_SIZE)
    mask = col_offs < n_cols 
    row_start_ptr = x_ptr + pid * x_row_stride 
    x_ptrs = row_start_ptr + col_offs 
    row = tl.load(x_ptrs, mask=mask, other=-float("inf"))
    # FLOP 1
    row_minus_max = row - tl.max(row, axis=0)  #substract max for numerical stability
    # FLOP 2
    row_exp = tl.exp(row_minus_max)
    row_sum = tl.sum(row_exp, axis=0)
    # FLOP 3
    out = row_exp / row_sum
    out_start_ptr = out_ptr + pid * out_row_stride 
    out_ptrs = out_start_ptr + col_offs
    tl.store(out_ptrs, out, mask=mask)

def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch softmax_kernel with one program per row."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    softmax_kernel[grid](
        x, out, x.stride(0), out.stride(0), N, BLOCK_SIZE=BLOCK_SIZE,
    )