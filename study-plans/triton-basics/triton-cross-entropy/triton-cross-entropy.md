# Mean Cross Entropy

A classifier gives each class a score called a **logit**. The target tells us which class is correct. Two classifiers can pick the same winning class and still give very different probabilities to the correct answer. Cross entropy measures that difference.

For a single example, the loss is the negative natural logarithm of the probability assigned to its target.

| Target probability | Loss |
| --- | --- |
| 0.9 | 0.105 |
| 0.5 | 0.693 |
| 0.1 | 2.303 |
| 0.01 | 4.605 |

Reducing the target probability by a factor of ten increases the loss by about 2.303. A single confident mistake can therefore have a large effect on the batch average.

## From scores to a loss

Softmax converts each score into a positive weight and divides it by the sum of all the weights. For a row of $C$ scores $z$ with target index $t$, the target probability is

$$
p_t=\frac{e^{z_t}}{\sum_{j=0}^{C-1}e^{z_j}}.
$$

Only one probability enters the loss, but every score affects its denominator. Increasing the score of a competing class takes probability away from the target, even when the target score stays fixed.

Taking the logarithm turns division into subtraction. This lets us work directly with the scores without storing a matrix of probabilities.

$$
-\log p_t=\log\left(\sum_{j=0}^{C-1}e^{z_j}\right)-z_t
$$

This form also helps when the target is very unlikely. For scores $[0,-200]$ with target 1, the target probability is so small that it rounds to zero in float32. Taking its logarithm would produce an infinite loss. The score difference still tells us that the loss is approximately 200.

## Keeping large scores within range

Scores of 1000 and 1001 are only one unit apart, yet both exponentials overflow in float32. Subtracting the same number from every score scales all the weights by a common factor. That factor cancels when we divide by their sum.

Choose the largest score $m$ as the reference. The largest shifted score is zero, so at least one weight is 1. The others are at most 1. For finite scores the shifted sum lies between 1 and $C$.

$$
\ell=\log\left(\sum_{j=0}^{C-1} e^{z_j-m}\right)-(z_t-m)
$$

The parentheses matter in floating-point arithmetic. Three equal scores give each class a probability of one third, so the loss is $\log 3\approx1.099$. This stays true if all three scores are ten million.

At ten million, neighboring float32 numbers are one unit apart. Adding 1.099 to ten million rounds the increment to 1. Subtracting ten million afterward gives 1 instead of 1.099. Keeping the target in the shifted coordinates avoids that loss of precision.

## Two rows with different targets

Consider a batch of two rows with three classes each. The first target is the last column, and the second target is the first column. The indices start at zero.

| Scores | Target index | Shifted scores | Shifted target |
| --- | --- | --- | --- |
| 1, 2, 3 | 2 | −2, −1, 0 | 0 |
| 0, 0, 5 | 0 | −5, −5, 0 | −5 |

The first row has a weight sum of $e^{-2}+e^{-1}+1\approx1.5032$. Its target has the highest score, so the loss is $\log(1.5032)\approx0.4076$.

The second row has a weight sum of $2e^{-5}+1\approx1.0135$. Its target is five units below the highest score. The loss is $\log(1.0135)+5\approx5.0134$.

The mean is about 2.7105. Dividing by the number of classes would give about 1.807 instead. Each row contributes one loss regardless of its width.

## What fits in a program

Each program handles one row. The row stride gives the distance in elements between consecutive row starts. The target index selects a column relative to the beginning of the current row. Using the same column relative to the beginning of the whole matrix would read a score from the first example.

The starter rounds the tile width up to a power of two. Three classes occupy a tile of four positions. The fourth position must leave both the maximum and the sum of weights unchanged.

For scores $[-3,-3,-3]$, padding with a score of zero would make the nonexistent class the largest. Even on a row of three zeros, the extra zero would add a fourth weight and change the loss from $\log 3$ to $\log 4$. Negative infinity stays below every finite score and contributes zero weight after the shift.

## Combining the rows

The programs finish independently and share one output scalar. Two programs could both read an initial total of zero, add their own losses and overwrite each other. An **atomic addition** protects each update so both contributions reach the total.

The supplied launcher clears the scalar before the kernel starts. After the kernel finishes, the launcher divides the total by the batch size. A program processing the last row has no guarantee that the earlier rows have finished. The row index identifies data, not execution order.

Atomic updates can arrive in different orders. Floating-point addition rounds intermediate sums, so different orders can give slightly different results. Equal contributions or exactly representable sums may also give identical results across runs.

Another design stores one loss per row and reduces those losses separately. That uses extra storage and a second reduction, but avoids competing updates to a single address. The relative cost depends on the batch size and GPU.

## Checks for common mistakes

* **Uniform scores.** Any target should give $\log C$. An error only at widths such as 3 or 17 suggests an extra class entered the reduction.
* **One repeated row.** Repeating a row and its target leaves the mean unchanged. A loss that grows with the batch size suggests a missing division.
* **Different targets.** Changing the target from the highest score to a score two units lower increases that row's loss by two. The weight sum stays the same.
* **A common shift.** Adding the same offset to all scores should preserve the loss when the score differences remain representable. A large change can reveal rounding in the final subtraction.