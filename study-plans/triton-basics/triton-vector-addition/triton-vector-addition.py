import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Pointers of tile elements to load from x and y ptrs
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n  #out-of-range elements gets masked out
    tile_x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tile_y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    res = tile_x + tile_y 
    tl.store(out_ptr + offs, res, mask=mask)


def solve(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """Launch vector_add_kernel on the provided tensors."""
    n = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)