# Dropout

During training, **dropout** randomly sets some activations to zero. An activation is a value a layer passes to the next layer. Because different activations can disappear on different training steps, the network has fewer opportunities to rely on one particular combination of features.

## Reading a dropout mask

A **mask** records which activations survive a training step. A one keeps the activation and a zero drops it. This problem supplies the mask, so the same input, mask and dropout probability always produce the same output.

With a dropout probability of $p=0.5$, inverted dropout doubles each surviving value.

| Input | Mask | Output |
| --- | --- | --- |
| 6 | 1 | 12 |
| −4 | 0 | 0 |
| 2 | 0 | 0 |
| −3 | 1 | −6 |

The negative activation in the last row keeps its sign. Its magnitude doubles just like the positive activation in the first row.

## Why the surviving values grow

An activation of six has two possible outcomes when the drop probability is one half. Half the time it becomes zero, and half the time it becomes twelve. Its average over many random masks approaches six.

$$
0.5\cdot0+0.5\cdot12=6
$$

This average includes both outcomes. A single mask can change the sum of the activations, and the number dropped in one batch can differ from the expected count.

## What the probability controls

At $p=0.25$, the probability of keeping an activation is $0.75$. A surviving six becomes eight, which gives the same expected value because $0.75\cdot8=6$.

Each CUDA thread has all the information it needs in one activation, its mask entry and the shared probability. The scale depends on that probability, so there is no need to count the ones in the mask.

With inverted dropout, this scaling happens during training. At inference, dropout is disabled and the activations pass through unchanged.