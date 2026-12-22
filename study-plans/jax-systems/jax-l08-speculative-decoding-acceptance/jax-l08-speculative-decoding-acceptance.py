import jax
import jax.numpy as jnp

def speculative_accept(draft_tokens: jax.Array, draft_probs: jax.Array, target_probs: jax.Array, accept_uniforms: jax.Array, sample_uniforms: jax.Array) -> dict:
    """
    Returns a dict with num_accepted, an int32 array of shape (B,), and tokens, an int32 array of shape (B, G + 1).
    """
    B, k = draft_tokens.shape

    # Pre-allocate output tensior padded with -1
    # output_token_ids = jnp.full((B, k + 1), -1, dtype=jnp.int32)
    # num_accepted_tokens = jnp.zeros((B,), dtype=jnp.int32)

    # Gather p(x_i) and q(x_i) for each drafted token x_i
    safe_ids = jnp.clip(draft_tokens, min=0)[..., None]  # [B, k, 1]
    p_x = jnp.take_along_axis(target_probs[:, :k, :], safe_ids, axis=-1).squeeze(-1)   # [B, k]
    q_x = jnp.take_along_axis(draft_probs, safe_ids, axis=-1).squeeze(-1)   # [B, k]

    # Rejection sampling test: accept if u < p(x_i) / q(x_i)
    u = accept_uniforms[:, :k]
    accept_ratio = p_x / jnp.maximum(q_x, 1e-8)
    accepted_mask = u < accept_ratio  # [B, k]

    # Mask out positions beyond each sequence's proposal_len (handles skipped seqs where len=0)
    positions = jnp.arange(k)[None, :]    # [1, k]
    valid_mask = draft_tokens >= 0
    accepted_mask &= valid_mask

    proposal_lens = jnp.sum(valid_mask, axis=-1)    # [B,]

    # 3. Find the first rejected position per sequence
    #    cumprod turns [True, True, False, True] -> [1, 1, 0, 0]
    prefix_accepted = jnp.cumprod(accepted_mask.astype(jnp.int32), axis=1)  # [B, k]
    num_accepted_tokens = jnp.sum(prefix_accepted, axis=1)  # [B]

    batch_idx = jnp.arange(B)

    # 1. Copy accepted draft tokens into the first k slots (rejected/padded stay -1)
    output_token_ids = jnp.full((B, k + 1), -1, dtype=jnp.int32)
    accepted_drafts = jnp.where(prefix_accepted.astype(bool), draft_tokens, -1)
    output_token_ids = output_token_ids.at[:, :k].set(accepted_drafts)
    
    # 2. Gather p and q at the first rejected (or bonus) position `num_accepted`
    #    Note: when prop_len == 0, num_accepted is 0, so this handles all 3 cases
    p_target = target_probs[batch_idx, num_accepted_tokens]                             # [B, V]
    q_target = draft_probs[batch_idx, jnp.minimum(num_accepted_tokens, k - 1)]         # [B, V]
    
    # 3. Compute residual distribution norm(max(0, p - q))
    residual = jnp.clip(p_target - q_target, min=0.0)                       # [B, V]
    residual_sum = jnp.sum(residual, axis=-1, keepdims=True)                # [B, 1]
    safe_residual = residual / jnp.maximum(residual_sum, 1e-8)         # [B, V]
    
    # Use residual only when rejected (n_acc < prop_len) and residual_sum > eps;
    # otherwise fall back to p_target (covers prop_len == 0, bonus token, and numerical edge case)
    use_residual = (num_accepted_tokens < proposal_lens)[:, None] & (residual_sum > 1e-8)
    sample_probs = jnp.where(use_residual, safe_residual, p_target)         # [B, V]
    
    # 4. Sample 1 token per sequence using `sample_uniforms` (replaces torch.multinomial)
    cdf = jnp.cumsum(sample_probs, axis=-1)                                 # [B, V]
    sampled_tokens = jnp.clip(
        jnp.sum(cdf < sample_uniforms[:, None], axis=-1),
        max=sample_probs.shape[-1] - 1,
    ).astype(jnp.int32)                                                     # [B,]
    
    # 5. Place the sampled (bonus / recovered / next) token at index `num_accepted`
    output_token_ids = output_token_ids.at[batch_idx, num_accepted_tokens].set(sampled_tokens)

    return {
        "num_accepted": num_accepted_tokens.astype(jnp.int32),
        "tokens": output_token_ids,
    }
