## Two ceilings

A kernel cannot run faster than the math units allow, and it cannot run faster than memory can deliver its data. Plotted against arithmetic intensity, the first is a flat roof and the second a slanted one; they meet at the ridge point.

## Reading real numbers

NVIDIA's GPU performance guide gives the V100 a ratio of about 139 FP16 Tensor Core operations per byte of DRAM traffic. A ReLU does about 0.25 operations per byte and is always memory bound; a large matrix multiply can reach hundreds and become compute bound, but only if the kernel reuses data well.