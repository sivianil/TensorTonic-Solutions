import jax
import jax.numpy as jnp
from jax import lax

def sample_top_k_top_p(logits: jax.Array, uniform: jax.Array, temperature: float, top_k: int, top_p: float) -> jax.Array:
    """
    Returns an int32 array of shape (B,) holding one sampled token index per row.
    """
    logits_scaled = logits / temperature
    topk_tokens, topk_indices = lax.top_k(logits_scaled, top_k, axis=-1)
    kth_largest = topk_tokens[:, -1:]
    logits_scaled = jnp.where(logits_scaled >= kth_largest, logits_scaled, -jnp.inf)
    log_probs = jax.nn.softmax(logits_scaled, axis=-1)
    log_probs_sort = jnp.sort(log_probs, axis=-1)[:, ::-1]
    mass_before = jnp.cumsum(log_probs_sort, axis=-1) - log_probs_sort
    nucleus = mass_before < top_p
    smallest_kept = jnp.min(jnp.where(nucleus, log_probs_sort, jnp.inf), axis=-1, keepdims=True)
    log_probs = jnp.where(log_probs >= smallest_kept, log_probs, 0.0)
    log_probs = log_probs / jnp.sum(log_probs, axis=-1, keepdims=True)
    cdf = jnp.cumsum(log_probs, axis=-1)
    token = jnp.sum(cdf <= uniform[:, None], axis=-1)
    return token.astype(jnp.int32)
    
    
    
