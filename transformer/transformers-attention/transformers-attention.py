import torch

def run_softmax(in_features, dim) -> torch.Tensor:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.
    """
    max_val = torch.max(in_features, dim=dim, keepdim=True).values
    in_features = (in_features - max_val).exp()
    total = torch.sum(in_features, dim=dim, keepdim=True)
    return in_features / total
    
def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns the scaled dot-product attention output.
    """
    qk = torch.einsum("bqd,bkd->bqk", Q, K)
    attn_weights = qk / (Q.shape[-1] ** 0.5)
    attn_weights = run_softmax(attn_weights, dim=-1)
    y = attn_weights @ V 
    return y