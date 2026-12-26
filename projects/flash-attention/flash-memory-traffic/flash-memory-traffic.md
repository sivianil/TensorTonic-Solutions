## Memory, not arithmetic

An A100 can do 312 trillion 16-bit floating point operations per second in its matrix units, but its main memory delivers about 1.5 to 2.0 TB per second. Softmax and masking do little arithmetic per number, so they spend nearly all their time waiting for memory. Horace He's essay Making Deep Learning Go Brrrr calls this being memory-bandwidth bound.

## Reading the counts

Standard attention moves about $4n^2$ numbers. Tiled attention moves about $2n^2 d / B_q$, where $B_q$ is block_q. With $d = 64$ and $B_q = 128$ that is about four times less, and the n by n matrices are never stored at all. The tile size is limited by the fast on-chip memory, 192 KB per streaming multiprocessor on an A100.

## What this does not count

Real standard attention makes extra passes for scaling, masking and dropout, and its backward pass reads the n by n matrices again. That is why the measured gap in the FlashAttention paper, 40.3 GB against 4.4 GB for GPT-2 medium, is larger than this simple count.