import math
import torch


def tiled_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_q: int, block_k: int) -> dict:
    """
    Returns the attention output and the log-sum-exp of each query's scores, computed tile by tile.
    """
    d = q.shape[-1]
    o = torch.empty(q.shape[0], v.shape[1], dtype=torch.float64)
    lse = torch.empty(q.shape[0], dtype=torch.float64)
    
    for i in range(0, q.shape[0], block_q):
        q_i = q[i : i + block_q]
        qtile_sz = q_i.shape[0]
        acc_i = torch.zeros(qtile_sz, v.shape[1], dtype=torch.float64)
        m_i = torch.full((qtile_sz,), float('-inf'), dtype=torch.float64)
        l_i = torch.zeros(qtile_sz, dtype=torch.float64)

        for j in range(0, k.shape[0], block_k):
            k_j = k[j : j + block_k]
            v_j = v[j : j + block_k]

            s_ij = q_i @ k_j.T * d ** -0.5
            m_ij = torch.maximum(m_i, s_ij.max(dim=1).values)
            P_ij = torch.exp(s_ij - m_ij[:, None])
            l_i = l_i * torch.exp(m_i - m_ij) + P_ij.sum(dim=1)

            acc_i = acc_i * torch.exp(m_i - m_ij)[:, None] + P_ij @ v_j 

            m_i = m_ij 

        o[i : i + qtile_sz] = acc_i / l_i[:, None]
        lse[i : i + qtile_sz] = m_i + torch.log(l_i)
            
    return {"output": o, "logsumexp": lse}
        
    
