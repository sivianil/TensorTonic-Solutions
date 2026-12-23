# RMSNorm Forward

Two rows can describe the same pattern at different magnitudes. In the rows $[1,-2,2]$ and $[10,-20,20]$, the second row is ten times as large at every position. Root mean square normalization (RMSNorm) gives each row its own divisor, bringing the two rows close together while preserving the relative sizes of their entries before the learned scaling.

## Measuring the size of a row

The arithmetic mean can hide large values when signs differ. The row $[-4,4]$ has a mean of zero, just like $[0,0]$. Squaring each entry first gives $[16,16]$ for the first row and $[0,0]$ for the second. The square root of the average brings the measurement back to the units of the original values. These rows have root mean squares of 4 and 0.

For a matrix $x$ with $M$ rows and $N$ columns, let $q_i$ be the mean square of row $i$. The index $k$ runs over its columns.

$$
q_i = \frac{1}{N}\sum_{k=0}^{N-1} x[i,k]^2
$$

A large entry has a disproportionate effect on this quantity. Doubling one entry quadruples its contribution to the sum. Because the divisor is shared, changing one feature can change every output in the same row. Features in other rows retain their own divisors.

## What the scale preserves

The divisor is $d_i=\sqrt{q_i+\epsilon}$, where $\epsilon$ is a small positive constant. Dividing every entry in a row by the same positive number preserves signs and ratios between nonzero entries. A second operation gives each column $j$ its own learned multiplier $\gamma[j]$. A negative multiplier can reverse a sign, and a zero multiplier removes that feature from the output.

These two scales behave differently. Changing $\gamma[1]$ affects only the second column, across all rows. Changing $x[0,1]$ can affect the entire first row, even when $\gamma[1]$ is zero, because the original entry still contributes to $q_0$.

LayerNorm first subtracts the row mean. On a constant row such as $[3,3,3]$, centering leaves zeros. RMSNorm preserves the positive offset. Before the learned multiplier, all three values are $3/\sqrt{9+\epsilon}$, close to one for a small $\epsilon$. This makes a constant nonzero row a useful way to distinguish the two operations.

## Following one row through the calculation

Take $x=[-2,1,2]$, $\gamma=[1,2,-0.5]$ and $\epsilon=0.0625$. The squares add up to $4+1+4=9$, so the mean square is $9/3=3$. The common divisor is $\sqrt{3.0625}=1.75$.

| Column | Input | After division | After scaling |
| --- | ---: | ---: | ---: |
| 0 | $-2$ | $-8/7$ | $-8/7$ |
| 1 | $1$ | $4/7$ | $8/7$ |
| 2 | $2$ | $8/7$ | $-4/7$ |

The first and last inputs have equal magnitude, so they contribute equally to the divisor. Their final magnitudes differ because the last column has a multiplier of $-0.5$. Applying the multipliers before measuring the row would change the divisor for every column.

## Small inputs and the role of epsilon

For an all-zero row, the divisor is $\sqrt{\epsilon}$. Every output stays zero, and division is well defined. For a nonzero row, the mean square immediately after division is

$$
\frac{q_i}{q_i+\epsilon}.
$$

When $q_i$ is much larger than $\epsilon$, this ratio is close to one. That explains why multiplying a row by ten usually makes little difference to its normalized values. When $q_i=\epsilon$, the ratio is only one half. Very small rows are therefore less strongly amplified than they would be with an exact unit RMS target. Adding $\epsilon$ after the square root changes that behavior.

## The width of a row and the width of a tile

Each Triton program owns a row. The starter chooses a power-of-two tile that covers all $N$ columns, so some positions can lie beyond the end. For the three-column example, a tile has four positions. There are two separate questions about the fourth position.

* **What does it contribute?** A zero contributes nothing to the sum of squares. Reading the next row instead would let that row influence the current divisor.
* **Does it count as a feature?** The row still has three features. Dividing by four gives $9/4=2.25$ instead of 3, making the divisor too small and the normalized magnitudes too large.

The same boundary applies to the column multipliers and the output. Reading a multiplier outside the vector is invalid even if the corresponding input is zero. An extra write could overwrite a valid result in another row.

Within the row, each input is needed both for its square and for the final rescaling. Keeping those values available while computing the reduction can save a second read. The multiplier vector is shared across rows, so its values may also be reused through the GPU cache. The actual traffic depends on the compiler and hardware.

## Precision during a reduction

This exercise uses float32 throughout. In mixed-precision models, rows may instead be stored in BF16. **Range** determines how large a number can become before it overflows. **Precision** determines how close two numbers can be while remaining distinguishable.

BF16 and float32 both have eight exponent bits, giving them similar ranges. BF16 has only seven stored fraction bits compared with 23 in float32. The difference matters when a partial sum grows large relative to the next term.

| Quantity | BF16 | Float32 |
| --- | ---: | ---: |
| Current sum | 256 | 256 |
| Next larger representable value | 258 | $256+2^{-15}$ |
| Rounded sum after adding 1 | 256 | 257 |

The exact sum 257 falls halfway between two BF16 values. Rounding to nearest with ties to even gives 256, losing the new term. Combining several small terms first can give a different rounded answer. This example illustrates one addition, and the order used by a parallel reduction can vary.

For a row of 1,024 threes, the exact sum of squares is 9,216, easily within the range of either format. Accumulating in float32 helps preserve small contributions as the sum grows. It cannot recover details already lost when the original values were rounded for storage.