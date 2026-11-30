## Why the order matters

Every program in a tile row of C reads the same rows of A, and every program in a tile column reads the same columns of B. When programs that run at the same time share those reads, the second reader finds the data already in the GPU's cache instead of going back to slow global memory.

## Row by row versus grouped

Row by row, the first wave of programs covers one long row of tiles, which share A but each need a different column of B. Grouping a few tile rows together makes the wave a squarer patch, so both A and B are shared. Triton's tutorial reports this simple change can improve performance by more than 10 percent on some hardware.