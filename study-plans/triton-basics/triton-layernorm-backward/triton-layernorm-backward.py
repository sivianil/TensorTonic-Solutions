import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_bwd_kernel(
    x_ptr, gamma_ptr, dy_ptr,
    dx_ptr, dgamma_ptr, dbeta_ptr,
    stride_x_row, stride_dy_row, stride_dx_row,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(axis=0)
    col_offs = tl.arange(0, BLOCK_SIZE)
    mask = col_offs < N 

    x_ptrs = x_ptr + col_offs + row_id * stride_x_row
    gamma_ptrs = gamma_ptr + col_offs 
    dy_ptrs = dy_ptr + col_offs + row_id * stride_dy_row
    dgamma_ptrs = dgamma_ptr + col_offs
    dbeta_ptrs = dbeta_ptr + col_offs

    x_tile = tl.load(x_ptrs, mask=mask, other=0.0)
    gamma = tl.load(gamma_ptrs, mask=mask, other=0.0)
    dy_tile = tl.load(dy_ptrs, mask=mask, other=0.0)

    mu_row = tl.sum(x_tile, axis=0) / N 
    centered = tl.where(mask, x_tile - mu_row, 0.0)
    var_row = tl.sum(centered * centered, axis=0) / N 
    rstd = tl.rsqrt(var_row + eps)
    
    x_hat = (x_tile - mu_row) * rstd
    dy_norm = dy_tile * gamma 
    x_hat = tl.where(mask, x_hat, 0.0)
    dy_norm = tl.where(mask, dy_norm, 0.0)

    dx_ptrs = dx_ptr + col_offs + row_id * stride_dx_row
    # Compute the intermediates c1 and c2
    c2 = tl.sum(dy_norm, axis=0) / N 
    c1 = tl.sum(dy_norm * x_hat, axis=0) / N 
    dx = rstd * (dy_norm - c2 - (c1 * x_hat))
    tl.store(dx_ptrs, dx, mask=mask)

    tl.atomic_add(dgamma_ptrs, dy_tile * x_hat, mask=mask)
    tl.atomic_add(dbeta_ptrs, dy_tile, mask=mask)
    

def solve(
    x: torch.Tensor, gamma: torch.Tensor, dy: torch.Tensor,
    dx_out: torch.Tensor, dgamma_out: torch.Tensor, dbeta_out: torch.Tensor,
    eps: float,
) -> None:
    """Launch the LayerNorm backward kernel: one program per row, atomic reductions for dgamma and dbeta."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    dgamma_out.zero_()
    dbeta_out.zero_()
    grid = (M,)
    layernorm_bwd_kernel[grid](
        x, gamma, dy,
        dx_out, dgamma_out, dbeta_out,
        x.stride(0), dy.stride(0), dx_out.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )