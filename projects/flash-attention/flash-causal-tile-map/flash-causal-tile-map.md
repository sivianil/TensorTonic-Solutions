## The causal mask

When a language model predicts token i, it must not look at tokens after i. Attention enforces this by setting every score with key j greater than query i to minus infinity, which gives them zero weight.

## Skipping is where the time goes

About half of the score matrix is masked. Standard attention computes those scores anyway and then throws them away. FlashAttention checks each tile first and never computes a fully masked one, which roughly halves the work for causal attention. Only the tiles on the diagonal need a mask inside them.