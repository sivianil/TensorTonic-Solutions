import torch

def run_softmax(in_features, dim) -> torch.Tensor:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    softmax normalizing the specified `dim`.
    """
    max_val = torch.max(in_features, dim=dim, keepdim=True).values
    in_features = (in_features - max_val).exp()
    total = torch.sum(in_features, dim=dim, keepdim=True)
    return in_features / total
    
def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    batch, seq_len = Q.shape[0], Q.shape[1]
    d_model = Q.shape[-1]
    d_k = int(d_model / num_heads)
    # Reshape the q, k, v into (..., num_heads, seq_len, d_model)
    q = (Q @ W_q).reshape(batch, seq_len, num_heads, d_k).transpose(1, 2)
    k = (K @ W_k).reshape(batch, seq_len, num_heads, d_k).transpose(1, 2)
    v = (V @ W_v).reshape(batch, seq_len, num_heads, d_k).transpose(1, 2)

    scores = q @ k.transpose (-2, -1)  # (B N T D @ B N D T -> B N T T)
    attn_weights = scores / d_k ** 0.5
    attn_weights = run_softmax(attn_weights, dim=-1)
    y = attn_weights @ v   # (B N T T @ B N T D -> B N T D)
    y = y.transpose(1, 2).reshape(batch, seq_len, d_model)
    
    return y @ W_o
    
