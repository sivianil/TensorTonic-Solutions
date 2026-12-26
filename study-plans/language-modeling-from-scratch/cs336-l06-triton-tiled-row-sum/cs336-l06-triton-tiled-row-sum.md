# Tiled Triton Row Sum

A row reduction combines every column in one row into a single number. The same pattern appears in normalization and in the denominator of softmax. A row can be much wider than the amount of data a GPU program can conveniently keep on the chip at once.

## How a tile limits temporary storage

A tile is a fixed-size group of neighboring logical columns. Dividing a row into tiles lets a program reuse a small amount of temporary storage as it works across the row. The row width determines how many values contribute. The tile width determines how many positions are considered together.

For a small arithmetic example, take the row [8, −3, 2, 5, 1, 4, −2]. Use groups of three on paper. The kernel uses larger power-of-two tile sizes.

| Group | Values | Group sum |
| --- | --- | --- |
| First | 8, −3, 2 | 7 |
| Second | 5, 1, 4 | 10 |
| Last | −2 | −2 |

The row total is 15. Another grouping gives the same mathematical result. Combining entries at the same position within successive groups gives 11, −2 and 6. Their sum is also 15. This flexibility lets a parallel reduction distribute the additions across multiple positions.

## What the last tile contributes

The final group contains only one real value. Its two unused positions have no corresponding memory locations in the row. For addition, zero is the identity element, meaning that adding it leaves a partial sum unchanged. Repeating the last valid value instead would count −2 three times.

A row whose width is exactly a multiple of the tile size has no incomplete group. A row of width zero has no groups at all. Its sum is zero, so a matrix with five such rows still has five output entries. A matrix with zero rows has no output entries.

## Physical spacing

Rows and columns describe the logical matrix. Strides tell us how far to move in memory to reach a neighbor along each dimension.

For a view with row stride 10 and column stride 2, the first three columns of row zero occupy offsets 0, 2 and 4. The corresponding columns of row one occupy offsets 10, 12 and 14. Adding the values at consecutive addresses would include unrelated entries and miss some of the intended ones.

A tile describes consecutive column numbers. Those numbers need not correspond to consecutive addresses. This is why a solution that works on a dense matrix can give a different result on a sliced view of exactly the same values.

## Why the accumulator has its own precision

A small contribution can disappear when added to a much larger running total in a narrow floating-point format. For example, around 4096 the next larger representable float16 value is 4100. Adding one to 4096 and rounding immediately to float16 gives 4096 again.

Accumulating in float32 preserves more of these small contributions. It cannot recover precision already lost when the inputs were stored, and changing the grouping of floating-point additions can still change the last few digits.

A useful test row contains one nonzero value just beyond a tile boundary. Its sum should equal that value. A zero result means the reduction lost the contribution, while twice the value suggests overlapping groups.