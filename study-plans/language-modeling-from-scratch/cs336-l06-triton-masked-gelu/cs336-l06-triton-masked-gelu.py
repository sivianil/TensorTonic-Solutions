import torch
import math 
import triton
import triton.language as tl
from triton.language.extra import libdevice
SQRT_2_OVER_PI =  tl.constexpr(math.sqrt(2.0 / math.pi))
    
@triton.jit
def masked_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """
    Returns nothing; writes GELU values through out_ptr.
    """
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    tile_x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tile_x_cubed = tile_x * tile_x * tile_x
    inner = SQRT_2_OVER_PI * (tile_x + 0.044715 * tile_x_cubed)
    gelu_values = 0.5 * tile_x * (1 + libdevice.tanh(inner))
    tl.store(out_ptr + offs, gelu_values, mask=mask)

def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    if x.shape != out.shape or x.device != out.device or x.dtype != out.dtype:
        raise ValueError("x and out must have matching shape, device, and dtype")
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("x must be a supported CUDA tensor")
    if not x.is_contiguous() or not out.is_contiguous():
        raise ValueError("x and out must be contiguous")
    if x.numel() == 0:
        return
    kernel_x = x
    kernel_out = out
    if x.dtype == torch.bfloat16 or x.dtype == torch.float16:
        kernel_x = x.to(torch.float32)
        kernel_out = torch.empty_like(x, dtype=torch.float32)
    block_size = 256
    grid = (triton.cdiv(x.numel(), block_size),)
    masked_gelu_kernel[grid](kernel_x, kernel_out, x.numel(), BLOCK_SIZE=block_size)
    if kernel_out is not out:
        out.copy_(kernel_out)
