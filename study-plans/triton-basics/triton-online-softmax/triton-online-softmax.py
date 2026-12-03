import torch
import triton
import triton.language as tl


@triton.jit
def online_softmax_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(axis=0)
    row_base_ptr = row_idx * N 

    running_max = -float("inf")
    running_norm = 0.0

    for start_ptr in range(0, N, BLOCK_SIZE):
        col_offsets = start_ptr + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < N 
        x_ptrs = x_ptr + row_base_ptr + col_offsets
        x_tile = tl.load(x_ptrs, mask=mask, other=-float("inf"))
        curr_max = tl.max(x_tile, axis=0)
        new_max = tl.maximum(running_max, curr_max)
        running_norm = running_norm * tl.exp(running_max - new_max) + tl.sum(tl.exp(x_tile - new_max))

        running_max = new_max

    for start_ptr in range(0, N, BLOCK_SIZE):
        col_offsets = start_ptr + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < N 
        x_ptrs = x_ptr + row_base_ptr + col_offsets
        x_tile = tl.load(x_ptrs, mask=mask, other=-float("inf"))
        output_shifted = tl.exp(x_tile - running_max) / running_norm
        out_ptrs = out_ptr + row_base_ptr + col_offsets
        tl.store(out_ptrs, output_shifted, mask=mask)

def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the online softmax kernel row-wise."""
    M, N = x.shape
    BLOCK_SIZE = 1024
    grid = (M,)
    online_softmax_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)