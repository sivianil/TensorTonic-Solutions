import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_fwd_kernel(
    x_ptr, gamma_ptr, out_ptr,
    stride_x_row, stride_out_row,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_ptr += row * stride_x_row
    out_ptr += row * stride_out_row

    # Compute variance with centered around zero mean
    var = 0.0
    cols = tl.arange(0, BLOCK_SIZE)
    a = tl.load(x_ptr + cols, mask=cols<N, other=0.0)
    var = tl.sum(a * a, axis=0) / N 

    gamma = tl.load(gamma_ptr + cols, mask=cols<N, other=0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    out = a * rstd * gamma 
    tl.store(out_ptr + cols, out, mask=cols<N)
    

def solve(x: torch.Tensor, gamma: torch.Tensor, out: torch.Tensor, eps: float) -> None:
    """
    Launch the RMSNorm forward kernel: one program per row.
    """
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    rmsnorm_fwd_kernel[grid](
        x, gamma, out,
        x.stride(0), out.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )