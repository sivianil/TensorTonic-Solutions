import math
import torch


def safe_softmax(scores: torch.Tensor) -> torch.Tensor:
    """
    Returns the softmax of each row of scores without overflowing.
    """
    row_maxes = scores.max(dim=-1, keepdim=True).values  # (n_rows, 1)
    masked_rows = torch.isneginf(row_maxes)  #boolean tensor of shape (n_rows, 1)
    safe_max = torch.where(masked_rows, 0.0, row_maxes)

    shifted_scores = scores - safe_max
    exp_scores = shifted_scores.exp()
    row_sums = exp_scores.sum(dim=-1, keepdim=True)
    norm = torch.where(masked_rows, 1.0, row_sums)
    out_scores = exp_scores / norm

    return out_scores
    
    
    
