import torch
import triton
import triton.language as tl


@triton.jit
def dropout_kernel(
    x_ptr, mask_ptr, out_ptr,
    n, p,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    indices = tl.arange(0, BLOCK_SIZE)
    offsets = start + indices
    mask = offsets < n
    x_tile = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    mask_tile = tl.load(mask_ptr + offsets, mask=mask, other=0.0)

    out = x_tile * mask_tile * 1.0 / (1.0 - p)
    tl.store(out_ptr + offsets, out, mask=mask)


def solve(x: torch.Tensor, mask: torch.Tensor, out: torch.Tensor, p: float) -> None:
    """
    Launch the dropout kernel: 1D grid over the input vector.
    """
    n = x.numel()
    BLOCK_SIZE = 1024
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    dropout_kernel[grid](
        x, mask, out,
        n, p,
        BLOCK_SIZE=BLOCK_SIZE,
    )