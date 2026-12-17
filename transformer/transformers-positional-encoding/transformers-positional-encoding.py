import torch

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    pe = torch.empty((seq_length, d_model), dtype=torch.float32)
    for pos in range(seq_length):
        for i in range(int(d_model/2)):
            theta_i = pos / (10000 ** ((2*i)/d_model))
            pe[pos, 2*i] = math.sin(theta_i)
            pe[pos, 2*i+1] = math.cos(theta_i)

    return pe