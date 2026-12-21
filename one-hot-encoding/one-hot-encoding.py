import numpy as np
import torch 
import torch.nn.functional as F 

def one_hot(y: list, num_classes=None) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, K).
    """
    k = max(y) + 1 if num_classes is None else num_classes
    res = np.zeros((len(y), k), dtype=float)
    res[np.arange(len(y)), y] = 1.0
    return res