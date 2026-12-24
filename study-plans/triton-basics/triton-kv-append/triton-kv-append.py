import torch
import triton
import triton.language as tl


@triton.jit
def kv_append_kernel(
    k_new_ptr, v_new_ptr, k_cache_ptr, v_cache_ptr,
    pos, D,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    global_offs = pid * BLOCK_SIZE + cols     
    mask = global_offs < D 
    k_new = tl.load(k_new_ptr + global_offs, mask=mask, other=0.0)
    v_new = tl.load(v_new_ptr + global_offs, mask=mask, other=0.0)

    tl.store(k_cache_ptr + global_offs + pos * D, k_new, mask=mask)
    tl.store(v_cache_ptr + global_offs + pos * D, v_new, mask=mask)
    

def solve(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos: int,
) -> None:
    """
    Write k_new and v_new into row `pos` of k_cache and v_cache in place.
    """
    D = k_new.numel()
    BLOCK_SIZE = 1024
    grid = ((D + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    kv_append_kernel[grid](
        k_new, v_new, k_cache, v_cache,
        pos, D,
        BLOCK_SIZE=BLOCK_SIZE,
    )