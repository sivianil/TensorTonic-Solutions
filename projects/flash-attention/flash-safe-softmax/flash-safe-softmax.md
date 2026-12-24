## Why softmax overflows

A 64-bit float tops out near 1.8e308, and exp(710) is already past it. float16, a 16-bit format GPUs often use for attention, tops out at 65504, so exp(12) already overflows. Real attention scores reach these sizes easily.

## Why subtracting the max is free

Multiplying the top and bottom of a fraction by the same number leaves it unchanged. Subtracting $m$ from every score multiplies every exponential by $e^{-m}$, so the weights stay identical while every exponent becomes at most 0.

## Masks

Attention hides keys by setting their scores to minus infinity before softmax. Their exponentials are exactly 0, so they take no weight. FlashAttention keeps this exact behavior.