import numpy as np
import torch 
import torch.nn.functional as F 

def one_hot(y: list, num_classes=None) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, K).
    """
    k = -1 if num_classes is None else num_classes
    tensor_y = torch.tensor(y, dtype=torch.int64)
    return F.one_hot(tensor_y, num_classes=k).numpy()