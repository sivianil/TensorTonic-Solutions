## One pass instead of two

Safe softmax reads the scores once to find the maximum and again to add up exponentials. Milakov and Gimelshein (2018) showed both can be done in a single pass by correcting the sum whenever the maximum changes.

## Why the correction works

The sum so far is $\sum e^{x_j - m}$. To measure it against a new maximum $m'$ instead, every term needs to become $e^{x_j - m'} = e^{x_j - m} \cdot e^{m - m'}$. The same factor multiplies every term, so the whole sum is multiplied by $e^{m - m'}$ at once.

## The bug that hides

Forgetting the correction gives exactly the right answer whenever the largest score is in the first chunk, because the maximum never changes. Tests with sorted or small inputs can pass while real attention, where the largest score can be anywhere, comes out wrong.