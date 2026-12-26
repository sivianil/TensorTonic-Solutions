import math
def causal_tile_map(seq_len: int, block_q: int, block_k: int) -> list[list[str]]:
    """
    Returns "full", "partial" or "skip" for every pair of query tile and key tile.
    """
    res = []
    for q_start in range(0, seq_len, block_q):
        q_end = min(q_start + block_q, seq_len) - 1
        qtile = []
        for k_start in range(0, seq_len, block_k):
            k_end = min(k_start + block_k, seq_len) - 1
            if k_start > q_end:
                qtile.append("skip")
            elif k_end <= q_start:
                qtile.append("full")
            else:
                qtile.append("partial")
        res.append(qtile)

    return res
    
