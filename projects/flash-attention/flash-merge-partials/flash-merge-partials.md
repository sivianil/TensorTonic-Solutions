## Why pieces can be combined at all

The softmax bottom is a sum over keys, and the output top is a weighted sum over keys. Sums split cleanly across any partition of the keys, as long as every part uses the same reference maximum for its exponentials.

## Where this is used

FlashAttention merges the running state with each new tile of keys. The same rule lets different GPU blocks handle different key ranges for one query and combine at the end, which is how long-context decoding splits the work (often called split-K or Flash-Decoding).