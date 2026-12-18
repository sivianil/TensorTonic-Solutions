import torch
def softmax(in_features, dim) -> torch.Tensor:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    softmax normalizing the specified `dim`.
    """
    max_val = torch.max(in_features, dim=dim, keepdim=True).values
    in_features = (in_features - max_val).exp()
    total = torch.sum(in_features, dim=dim, keepdim=True)
    return in_features / total
    
def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    mu = torch.mean(x, dim=-1, keepdim=True)
    sd = torch.std(x, dim=-1, keepdim=True, correction=0)
    shifted_x = (x - mu) / torch.sqrt(sd ** 2 + eps)
    y = gamma * shifted_x + beta
    return y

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
    attn_weights = softmax(attn_weights, dim=-1)
    y = attn_weights @ v   # (B N T T @ B N T D -> B N T D)
    y = y.transpose(1, 2).reshape(batch, seq_len, d_model)
    
    return y @ W_o

def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    """
    return torch.relu(x @ W1 + b1) @ W2 + b2

def encoder_block(x: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                  W_o: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                  W2: torch.Tensor, b2: torch.Tensor, gamma1: torch.Tensor,
                  beta1: torch.Tensor, gamma2: torch.Tensor, beta2: torch.Tensor,
                  num_heads: int) -> torch.Tensor:
    """
    Returns the post-normalized Transformer encoder states with the shape and dtype of x.
    """
    mha = multi_head_attention(x, x, x, W_q, W_k, W_v, W_o, num_heads)
    z = layer_norm(x + mha, gamma1, beta1)
    y = layer_norm(z + feed_forward(z, W1, b1, W2, b2), gamma2, beta2)
    return y
    