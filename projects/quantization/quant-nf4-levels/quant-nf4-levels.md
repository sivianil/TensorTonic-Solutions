## Quantiles instead of a grid

If weights follow a known distribution, the levels that use the 4 bits best put the same probability mass between neighbouring levels. For a normal distribution those are its quantiles, which crowd around zero.

## Exact zero

A symmetric set of 16 quantiles would have no level at 0. QLoRA builds 8 quantiles for the positive half and 7 for the negative half and shares a single 0, which is why the levels are not symmetric.