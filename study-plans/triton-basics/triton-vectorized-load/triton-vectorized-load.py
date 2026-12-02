import torch
import triton
import triton.language as tl


@triton.jit
def vectorized_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # start pointer of the program we're in
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE) #offsets of the tile processing currently
    mask = offs < n 
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    out = x + y   # equivalent to tl.add(x, y)
    tl.store(out_ptr + offs, out, mask=mask)


def solve(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """Launch vectorized_add_kernel with a large BLOCK_SIZE for long arrays."""
    n = x.numel()
    BLOCK_SIZE = 4096
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    vectorized_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)