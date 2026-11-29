import numpy as np
def gpu_occupancy(
    threads_per_block: int, registers_per_thread: int, shared_mem_per_block: int,
    max_threads_per_sm: int, max_warps_per_sm: int, max_blocks_per_sm: int,
    max_registers_per_sm: int, max_shared_mem_per_sm: int, warp_size: int = 32,
) -> dict:
    """
    Returns a dict: blocks_per_sm (int), resident_warps (int), occupancy (float).
    """
    warps_per_block = np.ceil(threads_per_block/warp_size).astype(int)

    effective_threads = warps_per_block * warp_size

    blocks_per_sm = float('inf')
    blocks_per_sm = min(blocks_per_sm, max_threads_per_sm // effective_threads)
    blocks_per_sm = min(blocks_per_sm, max_warps_per_sm // warps_per_block)
    registers_per_sm = registers_per_thread * effective_threads
    if registers_per_sm != 0:
        blocks_per_sm = min(blocks_per_sm, max_registers_per_sm // registers_per_sm)
    if shared_mem_per_block != 0:
        blocks_per_sm = min(blocks_per_sm, max_shared_mem_per_sm // shared_mem_per_block)
    resident_warps = blocks_per_sm * warps_per_block
    occupancy = resident_warps / max_warps_per_sm
    
    return {"blocks_per_sm": blocks_per_sm,"resident_warps": resident_warps ,"occupancy": occupancy}