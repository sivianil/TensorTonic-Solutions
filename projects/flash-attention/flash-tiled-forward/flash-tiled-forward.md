## Same arithmetic, different order

Tiled attention does the same multiplications and additions as standard attention, plus a few rescales. It returns the same numbers up to rounding. What changes is which numbers exist at the same time, since only a tile of scores is held instead of the whole matrix.

## Why that makes it fast on a GPU

A GPU has a large, slower main memory and a tiny, very fast on-chip memory. Standard attention writes the full score matrix to main memory and reads it back for softmax and again for the output. Tiled attention keeps each tile on chip, so the score matrix never travels to main memory at all. Dao et al. (2022) measured attention for GPT-2 medium on an A100 moving 40.3 GB in the standard version and 4.4 GB with FlashAttention.

## The log-sum-exp

The backward pass needs the softmax weights. Instead of saving the full weight matrix, FlashAttention saves one number per query, m plus log l, and recomputes the weights tile by tile when needed.