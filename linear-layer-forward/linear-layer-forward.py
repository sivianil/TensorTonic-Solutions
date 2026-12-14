import torch
from torch.nn import functional as F 
def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here
    input_tensor = torch.Tensor(X)
    weight_tensor = torch.Tensor(W)
    bias_tensor = torch.Tensor(b)
    return F.linear(input_tensor, weight_tensor.T, bias_tensor).tolist()
        
    