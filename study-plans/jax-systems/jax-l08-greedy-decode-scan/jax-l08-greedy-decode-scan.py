import jax
import jax.numpy as jnp
from jax import lax

def greedy_decode(params: dict, start_tokens: jax.Array, h0: jax.Array, num_steps: int) -> dict:
    """
    Returns a dict with tokens, an int32 array of shape (B, num_steps), and log_probs, a float32 array of shape (B, num_steps).
    """
    E = jnp.asarray(params["embed"], dtype=jnp.float32)
    W_hh = jnp.asarray(params["w_hh"], dtype=jnp.float32)
    b_h = jnp.asarray(params["b_h"], dtype=jnp.float32)
    W_out = jnp.asarray(params["w_out"], dtype=jnp.float32)
    b_out = jnp.asarray(params["b_out"], dtype=jnp.float32)

    h_init = jnp.asarray(h0, dtype=jnp.float32)
    y_init = jnp.asarray(start_tokens, dtype=jnp.int32)
    
    def step(carry, _):
        h_prev, y_prev = carry
        E_prev = E[y_prev]
        h_t = jnp.tanh(E_prev + h_prev @ W_hh + b_h).astype(jnp.float32) # (B, H)

        # Matrix multiplication (supports batched @)
        logits = (h_t @ W_out + b_out).astype(jnp.float32)  # (B, V)

        # pick highest-scoring token index along the vocab axis
        y_t = jnp.argmax(logits, axis=-1).astype(jnp.int32) # (B, )

        #compute log probs over the vocabulary and gather value at index y_t 
        log_probs_all = jax.nn.log_softmax(logits, axis=-1)  # (B, V)

        r_t = (
            jnp.take_along_axis(log_probs_all, y_t[..., None], axis=-1)
            .squeeze(-1)
            .astype(jnp.float32)
        )   # (B, )

        return (h_t, y_t), (y_t, r_t)
        
    _, (tokens_tb, lps_tb) =jax.lax.scan(
        step, (h_init, y_init), xs=None, length=num_steps
    )

    tokens = jnp.swapaxes(tokens_tb, 0, 1).astype(jnp.int32)  #  (B, num_steps)
    log_probs = jnp.swapaxes(lps_tb, 0, 1).astype(jnp.float32)  # (B, num_steps)
    
    return {"tokens": tokens, "log_probs": log_probs}
    
        
