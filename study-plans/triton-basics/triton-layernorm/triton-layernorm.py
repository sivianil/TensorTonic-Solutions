import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_fwd_kernel(
    x_ptr, gamma_ptr, beta_ptr, out_ptr,
    stride_x_row, stride_out_row,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(axis=0)
    col_offs = tl.arange(0, BLOCK_SIZE)
    mask = col_offs < N 
    
    x_ptrs = x_ptr + col_offs + row_idx * stride_x_row
    gamma_ptrs = gamma_ptr + col_offs
    beta_ptrs = beta_ptr + col_offs
    
    row_tile = tl.load(x_ptrs, mask=mask, other=0.0)
    gamma = tl.load(gamma_ptrs, mask=mask, other=0.0)
    beta = tl.load(beta_ptrs, mask=mask, other=0.0)
    
    mu_row = tl.sum(row_tile, axis=0) / N 
    centered = tl.where(mask, row_tile - mu_row, 0.0)
    var_row = tl.sum(centered * centered, axis=0) / N 

    row_shifted = (row_tile - mu_row) * tl.rsqrt(var_row + eps)

    out_ptrs = out_ptr + col_offs + row_idx * stride_out_row
    out_norm = row_shifted * gamma + beta 
    tl.store(out_ptrs, out_norm, mask=mask)

def solve(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, out: torch.Tensor, eps: float) -> None:
    """Launch the LayerNorm forward kernel: one program per row."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    layernorm_fwd_kernel[grid](
        x, gamma, beta, out,
        x.stride(0), out.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )