import torch

def vae_encoder(x: torch.Tensor, W_mu: torch.Tensor, b_mu: torch.Tensor,
                W_logvar: torch.Tensor, b_logvar: torch.Tensor) -> dict:
    """
    Returns a dictionary with mu and log_var, each of shape (B, L) with the dtype of x.
    """
    mu = x @ W_mu + b_mu 
    log_var = x @ W_logvar + b_logvar

    return {"mu": mu, "log_var": log_var}
