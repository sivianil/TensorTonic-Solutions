import math
import torch


def online_softmax(scores: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """
    Returns the running max and running sum after each chunk, one row per chunk.
    """
    m = float("-inf")   # running max
    l = 0.0     # running sum

    n_chunks = math.ceil(scores.shape[0]/chunk_size)
    chunks = []

    for i in range(n_chunks):
        chunk = scores[i * chunk_size : (i + 1) * chunk_size]
        curr_max = chunk.max(dim=-1).values
        
        if curr_max > m:
            l_new = l * torch.exp(m - curr_max) + torch.sum(torch.exp(chunk - curr_max)) 
            m = curr_max
            l = l_new 
        else:
            l += torch.sum(torch.exp(chunk - m))

        chunks.append(torch.stack([m, l]))

    return torch.stack(chunks)
    
