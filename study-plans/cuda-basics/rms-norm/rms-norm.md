# RMS Normalization

**Root mean square** (RMS) measures the typical magnitude of a group of values. RMS normalization uses that magnitude to put rows with very different scales on a comparable footing. It preserves the sign of each input before the learned scale is applied.

## Why the squares matter

The values −3 and 3 have a mean of zero, even though both are three units away from zero. Squaring the values prevents positive and negative entries from cancelling.

For the row $[3,4]$, the mean of the squares is

$$
\frac{3^2+4^2}{2}=12.5
$$

The square root brings the measurement back to the units of the original values.

$$
\operatorname{RMS}=\sqrt{12.5}\approx 3.5355
$$

The denominator in this exercise includes a small positive $\varepsilon$ inside the square root. With $\varepsilon=10^{-5}$ and both scale values set to one, the result is approximately $[0.8485,1.1314]$.

## How RMSNorm differs from LayerNorm

LayerNorm measures distances from the row mean. RMSNorm measures distances from zero. The difference is especially clear for a row whose entries are all equal.

| Input row | LayerNorm | RMSNorm |
|---|---|---|
| [3, 3] | [0, 0] | [1, 1] |
| [−3, −3] | [0, 0] | [−1, −1] |
| [−3, 3] | [−1, 1] | [−1, 1] |

These values are rounded to four decimal places with unit scales, zero LayerNorm shifts and $\varepsilon=10^{-5}$. A row of zeros produces zeros in both cases because the stabilizing term keeps the denominator positive.

## One magnitude per row, one scale per feature

The row supplies a common denominator. Each column also has a learned multiplier $\gamma$ that applies to that feature across all rows. In this exercise there is no separate shift.

For the normalized pair $[0.8485,1.1314]$, scales of 2 and 0.5 give approximately $[1.6971,0.5657]$ using the unrounded values. The first feature gains influence while the second loses some.

## What the threads share

The starter code assigns a block of 256 threads to each row. All outputs in that row depend on the same sum of squares. For a row with 512 features, the total must include all 512 contributions, even though the block has only 256 threads.

The block can combine partial sums to obtain that shared total. Once it is available, each feature has its own input and scale, and no statistic from another row is needed.