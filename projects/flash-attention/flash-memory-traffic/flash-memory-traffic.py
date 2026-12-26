import math
def count_memory_traffic(seq_len: int, head_dim: int, block_q: int, block_k: int, causal: bool) -> dict:
    """
    Returns how many numbers standard and tiled attention read from and write to main memory.
    """
    standard_reads = 3 * seq_len * head_dim + 2 * seq_len ** 2
    standard_writes = 2 * seq_len ** 2 + seq_len * head_dim

    flash_reads, flash_writes = 0, 0
    for q_start in range(0, seq_len, block_q):
        q_tile = min(block_q, seq_len - q_start)
        q_end = q_start + q_tile - 1
        flash_reads += q_tile * head_dim
        for k_start in range(0, seq_len, block_k):
            kv_tile = min(block_k, seq_len - k_start)
            if causal and k_start > q_end:
                continue 
            flash_reads += 2 * kv_tile * head_dim
        flash_writes += q_tile * head_dim

    return {
        "standard_reads": standard_reads,
        "standard_writes": standard_writes,
        "flash_reads": flash_reads,
        "flash_writes": flash_writes,
    }
        
