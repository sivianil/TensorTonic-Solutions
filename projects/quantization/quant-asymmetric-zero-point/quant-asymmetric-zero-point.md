## Scale and zero point

A uniform quantizer is a grid of equally spaced real values. The scale is the grid spacing and the zero point says where 0 sits on the grid. Storing the code q and computing S (q minus Z) gives the real value back.

## Symmetric versus asymmetric

Symmetric quantization fixes the zero point in the middle and uses the largest absolute value to set the scale. It is simpler, and weights are roughly symmetric around 0, so it is the usual choice for them. Activations after GELU or ReLU are skewed, and an asymmetric range fits them better.