# <span style="font-size: 20px;">Transformer Encoder Block</span>

<span style="font-size: 14px;">The encoder block is the fundamental repeating unit of the Transformer encoder. Each block contains two sub-layers, Multi-Head Self-Attention (MHA) and a position-wise Feed-Forward Network (FFN), each wrapped with a residual connection and followed by Layer Normalization. Stacking $N$ identical blocks produces the full encoder.</span>

<span style="font-size: 14px;">Introduced in "Attention Is All You Need" (Vaswani et al., 2017), the encoder block replaced recurrence entirely with attention-based token mixing and per-position feed-forward computation. The design remains the backbone of BERT, ViT, and many encoder-based architectures.</span>

---

## <span style="font-size: 16px;">What It Is</span>

<span style="font-size: 14px;">An encoder block is one complete repeating unit of the Transformer encoder. It takes a sequence of vectors $X \in \mathbb{R}^{T \times d_{\text{model}}}$ and produces an output of the same shape. The block does not change the sequence length or the hidden dimension, so it only refines the representation. In this problem x also has a leading batch dimension, and every sequence in the batch is processed on its own.</span>

<span style="font-size: 14px;">Internally, the block has exactly two sub-layers arranged in a fixed order:</span>

* <span style="font-size: 14px;">**Sub-layer 1 is Multi-Head Self-Attention (MHA).** Every token attends to every other token in the sequence. This is the "token mixing" step. Because this is self-attention, the queries, keys, and values all come from the same input.</span>
* <span style="font-size: 14px;">**Sub-layer 2 is the position-wise Feed-Forward Network (FFN).** It is a two-layer MLP applied independently to each position. This is the "channel mixing" step, where each token's representation is transformed without any interaction with other tokens.</span>

<span style="font-size: 14px;">Each sub-layer is wrapped with a residual connection and followed by Layer Normalization. The output of one block becomes the input to the next, and the final block's output is the encoder's representation.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

<span style="font-size: 14px;">The encoder block computes two sub-layer operations sequentially. Let $X$ be the input to the block.</span>

<span style="font-size: 14px;">**Sub-layer 1** applies self-attention, a residual connection, and LayerNorm.</span>

$$
X' = \text{LayerNorm}(X + \text{MHA}(X, X, X))
$$

<span style="font-size: 14px;">Here $\text{MHA}(X, X, X)$ means the query, key, and value matrices are all derived from the same input $X$. The residual adds the original $X$ to the attention output, then LayerNorm is applied to the sum.</span>

<span style="font-size: 14px;">**Sub-layer 2** applies the FFN, a residual connection, and LayerNorm.</span>

$$
\text{output} = \text{LayerNorm}(X' + \text{FFN}(X'))
$$

<span style="font-size: 14px;">The FFN itself is defined as:</span>

$$
\text{FFN}(x) = \text{ReLU}(x W_1 + b_1) W_2 + b_2
$$

<span style="font-size: 14px;">where $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff} \times d_{\text{model}}}$, and $d_{ff} = 2048$ in the original paper (4x expansion from $d_{\text{model}} = 512$).</span>

<span style="font-size: 14px;">The general pattern for both sub-layers can be written uniformly:</span>

$$
\text{SubLayerOutput} = \text{LayerNorm}(x + \text{SubLayer}(x))
$$

<span style="font-size: 14px;">This uniform wrapping is what the paper describes as "a residual connection around each of the two sub-layers, followed by layer normalization."</span>

<span style="font-size: 14px;">LayerNorm treats the vector $v$ at each position on its own, over the last dimension:</span>

$$
\text{LayerNorm}(v) = \gamma \odot \frac{v - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

<span style="font-size: 14px;">Here $\mu$ is the mean of $v$, $\sigma^2$ is its population variance, which divides by $d_{\text{model}}$, and $\epsilon = 10^{-6}$ sits inside the square root. The first LayerNorm has its own scale and shift, $\gamma_1$ and $\beta_1$, and the second has $\gamma_2$ and $\beta_2$. In PyTorch, torch.var and torch.std divide by $d_{\text{model}} - 1$ unless they are called with correction=0.</span>

---

## <span style="font-size: 16px;">The Two Sub-Layers</span>

<span style="font-size: 14px;">The two sub-layers serve fundamentally different purposes, and understanding the division of labor is key to understanding the encoder block.</span>

<span style="font-size: 14px;">**Sub-layer 1 is Multi-Head Self-Attention (token mixing).** This sub-layer allows every token to gather information from every other token. Given input $X$, it computes:</span>

$$
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
$$

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

<span style="font-size: 14px;">$Q$, $K$, and $V$ are all projected from the same $X$, which is what makes it "self"-attention. In the multi-head variant, $h$ separate attention computations run in parallel on subspaces of dimension $d_k = d_{\text{model}} / h$, then outputs are concatenated and multiplied from the right by $W_O$. Head $i$, counting from 1, uses columns $(i-1)d_k$ to $id_k - 1$ of the projected $Q$, $K$, and $V$, and its softmax runs over key positions. With $h = 8$, each head uses $d_k = 64$.</span>

<span style="font-size: 14px;">The attention weights form a $T \times T$ matrix where each row sums to 1, representing how much each token attends to every other token. The encoder uses full bidirectional attention with no causal mask.</span>

<span style="font-size: 14px;">**Sub-layer 2 is the position-wise FFN (channel mixing).** This sub-layer processes each token independently through the same two-layer MLP. "Position-wise" means the network is applied to each position separately with shared weights, so no information flows between positions.</span>

<span style="font-size: 14px;">The FFN expands from $d_{\text{model}}$ to $d_{ff}$, applies ReLU, then projects back. The expansion to $d_{ff} = 4 \times d_{\text{model}}$ gives capacity to learn complex per-token transformations. Think of attention as "which tokens should talk to each other" and FFN as "what to do with the information each token has gathered."</span>

---

## <span style="font-size: 16px;">Post-Norm Architecture</span>

<span style="font-size: 14px;">The original Transformer uses what is now called the "Post-Norm" configuration: LayerNorm is applied **after** the residual addition. This is distinct from the "Pre-Norm" variant used in GPT-2, LLaMA, and most modern architectures.</span>

<span style="font-size: 14px;">**Post-Norm**, the arrangement of the original Transformer, computes</span>

$$
\text{output} = \text{LayerNorm}(x + \text{SubLayer}(x))
$$

<span style="font-size: 14px;">**Pre-Norm**, the modern variant, computes</span>

$$
\text{output} = x + \text{SubLayer}(\text{LayerNorm}(x))
$$

<span style="font-size: 14px;">The difference matters for training stability:</span>

* <span style="font-size: 14px;">**Post-Norm** normalizes the combined signal (residual + sub-layer output). The sub-layer receives unnormalized input, which can have growing magnitude in deeper stacks. This makes training sensitive to learning rate and often requires warmup. However, post-norm can produce better final performance because the full representational capacity flows through the residual path.</span>
* <span style="font-size: 14px;">**Pre-Norm** normalizes the input before the sub-layer, ensuring stable inputs regardless of depth. This eliminates the need for careful warmup, but some studies report slightly lower final quality compared to well-tuned post-norm.</span>

<span style="font-size: 14px;">When implementing the original Transformer encoder block, it is essential to use post-norm. Placing LayerNorm in the wrong position changes the gradient flow entirely.</span>

---

## <span style="font-size: 16px;">Residual Connections</span>

<span style="font-size: 14px;">Each sub-layer is wrapped with a residual (skip) connection. Instead of computing $y = f(x)$, the block computes $y = x + f(x)$. This simple addition has profound consequences.</span>

<span style="font-size: 14px;">**Gradient highways.** During backpropagation, the gradient of $y = x + f(x)$ with respect to $x$ is:</span>

$$
\frac{\partial y}{\partial x} = I + \frac{\partial f(x)}{\partial x}
$$

<span style="font-size: 14px;">The identity matrix $I$ ensures gradients always have a direct path through the residual connection. Even if $\frac{\partial f}{\partial x}$ vanishes, the gradient through the identity path is exactly 1. This prevents the vanishing gradient problem.</span>

<span style="font-size: 14px;">**Enabling deep stacking.** The original Transformer uses $N = 6$ encoder blocks, meaning 12 sub-layers total. The skip connections allow each sub-layer to learn a small refinement rather than a complete transformation, which is a much easier optimization target.</span>

<span style="font-size: 14px;">**Dimension constraint.** For $x + f(x)$ to work, the sub-layer output must match the input dimension. This is why $d_{\text{model}}$ remains constant throughout the encoder. The paper notes: "all sub-layers in the model produce outputs of dimension $d_{\text{model}} = 512$" to facilitate these residual connections.</span>

---

## <span style="font-size: 16px;">Why This Specific Order</span>

<span style="font-size: 14px;">The encoder block always runs attention first, then FFN. This ordering is not arbitrary.</span>

<span style="font-size: 14px;">**Step 1 lets attention capture dependencies.** Self-attention allows each token to read from all other tokens. After this step, each position's representation has been enriched with contextual information from the entire sequence. A token like "bank" can now carry information about whether "river" or "money" appeared nearby.</span>

<span style="font-size: 14px;">**Step 2 lets the FFN process each position.** The feed-forward sub-layer takes the context-enriched representation and applies a nonlinear transformation independently at each position. This is where the model "processes" what each token means given its context. Research has shown FFN layers act as key-value memories storing factual associations.</span>

<span style="font-size: 14px;">**Step 3 lets LayerNorm stabilize the result.** After each sub-layer (with its residual addition), LayerNorm re-centers and re-scales the activations, preventing drift to extreme magnitudes.</span>

<span style="font-size: 14px;">If the order were reversed (FFN first, then attention), each token would be transformed in isolation before seeing its context. The attention layer would then mix already-transformed representations without contextual guidance. The attention-then-FFN order ensures contextual gathering happens before per-position reasoning.</span>

---

## <span style="font-size: 16px;">Paper Context</span>

<span style="font-size: 14px;">The encoder block was introduced in "Attention Is All You Need" (Vaswani et al., 2017). The paper's encoder uses the following configuration.</span>

* <span style="font-size: 14px;">The number of blocks $N$ is 6, and the identical encoder layers are stacked sequentially.</span>
* <span style="font-size: 14px;">The model dimension $d_{\text{model}}$ is 512.</span>
* <span style="font-size: 14px;">There are $h = 8$ attention heads, each with $d_k = d_v = 64$.</span>
* <span style="font-size: 14px;">The FFN inner dimension $d_{ff}$ is 2048, a 4x expansion.</span>
* <span style="font-size: 14px;">Normalization is Post-LayerNorm, applied after the residual addition.</span>
* <span style="font-size: 14px;">Dropout with $P_{\text{drop}} = 0.1$ is applied to each sub-layer output before the residual addition. The block in this problem leaves dropout out.</span>

<span style="font-size: 14px;">The paper states: "Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network. We employ a residual connection around each of the two sub-layers, followed by layer normalization."</span>

<span style="font-size: 14px;">The encoder was designed for the source side of machine translation. Unlike the decoder, it has no causal mask, so every token attends to every other token bidirectionally. This is what BERT later exploited for masked language modeling. With dropout, the full computation is $\text{LayerNorm}(x + \text{Dropout}(\text{SubLayer}(x)))$.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

<span style="font-size: 14px;">Let us trace a concrete input through one encoder block with $d_{\text{model}} = 4$, $T = 2$, one attention head, and $d_{ff} = 8$.</span>

<span style="font-size: 14px;">The input, after embedding and positional encoding, is</span>

$$
X = \begin{bmatrix} 1.0 & 0.5 & -0.5 & 0.2 \\ 0.3 & -0.1 & 0.8 & -0.4 \end{bmatrix}
$$

<span style="font-size: 14px;">**Sub-layer 1 is self-attention.** Assume the single-head attention produces</span>

$$
\text{MHA}(X, X, X) = \begin{bmatrix} 0.12 & -0.08 & 0.15 & -0.03 \\ 0.09 & -0.05 & 0.11 & -0.02 \end{bmatrix}
$$

<span style="font-size: 14px;">The residual addition gives</span>

$$
X + \text{MHA} = \begin{bmatrix} 1.12 & 0.42 & -0.35 & 0.17 \\ 0.39 & -0.15 & 0.91 & -0.42 \end{bmatrix}
$$

<span style="font-size: 14px;">**LayerNorm (post-norm).** Token 1 is $[1.12, 0.42, -0.35, 0.17]$, with mean $\mu = 0.34$ and population standard deviation $\sigma = 0.529$. Token 2 has $\mu = 0.1825$ and $\sigma = 0.511$. Normalizing with $\gamma = 1$, $\beta = 0$, and $\epsilon = 10^{-6}$ gives</span>

$$
X' = \begin{bmatrix} 1.47 & 0.15 & -1.30 & -0.32 \\ 0.41 & -0.65 & 1.42 & -1.18 \end{bmatrix}
$$

<span style="font-size: 14px;">**Sub-layer 2 is the FFN.** Suppose $\text{ReLU}(X' W_1 + b_1) W_2 + b_2$ produces</span>

$$
\text{FFN}(X') = \begin{bmatrix} 0.08 & -0.12 & 0.05 & 0.10 \\ -0.06 & 0.09 & -0.03 & 0.07 \end{bmatrix}
$$

<span style="font-size: 14px;">The residual addition gives</span>

$$
X' + \text{FFN}(X') = \begin{bmatrix} 1.55 & 0.03 & -1.25 & -0.22 \\ 0.35 & -0.56 & 1.39 & -1.11 \end{bmatrix}
$$

<span style="font-size: 14px;">**LayerNorm (post-norm).** Normalizing again per token gives</span>

$$
\text{output} = \begin{bmatrix} 1.52 & 0.00 & -1.28 & -0.25 \\ 0.35 & -0.61 & 1.45 & -1.19 \end{bmatrix}
$$

<span style="font-size: 14px;">The output shape matches the input shape, $(2, 4)$. Each sub-layer contributed a small refinement via its residual, and LayerNorm kept activations well-scaled. This output flows to the next block or, if final, to the decoder's cross-attention.</span>

---

## <span style="font-size: 16px;">The Encoder Stack</span>

<span style="font-size: 14px;">The full encoder consists of $N = 6$ identical blocks stacked sequentially. "Identical" means same architecture (two sub-layers with residual + post-LayerNorm), but each block has its own learned parameters.</span>

<span style="font-size: 14px;">**Progressive refinement.** Early blocks tend to capture local syntactic patterns (subject-verb agreement, phrase structure). Middle blocks build semantic relationships (coreference, entity types). Later blocks produce task-ready representations encoding global relationships.</span>

<span style="font-size: 14px;">**Information flow.** Because encoder self-attention has no causal mask, every token can attend to every other token at every layer. By stacking 6 blocks, the model builds increasingly abstract and compositional representations.</span>

<span style="font-size: 14px;">**Output to decoder.** The final block's output $\in \mathbb{R}^{T \times d_{\text{model}}}$ is used by decoder cross-attention as the key and value source. For encoder-only models like BERT, this output feeds directly into task-specific heads.</span>

<span style="font-size: 14px;">**The choice of 6 blocks.** $N = 6$ balances capacity and training cost for translation. BERT-Base uses 12, BERT-Large uses 24. Each block adds roughly $4 d_{\text{model}}^2 + 2 d_{\text{model}} d_{ff}$ parameters plus LayerNorm parameters.</span>

---

## <span style="font-size: 16px;">Common Pitfalls</span>

<span style="font-size: 14px;">When implementing the encoder block, several mistakes commonly arise:</span>

* <span style="font-size: 14px;">**Wrong LayerNorm placement (post-norm vs. pre-norm).** The original Transformer uses post-norm: $\text{LN}(x + f(x))$. Many modern implementations default to pre-norm: $x + f(\text{LN}(x))$. Using the wrong one changes the gradient flow and training dynamics entirely.</span>
* <span style="font-size: 14px;">**Incorrect residual connections.** The residual must add the sub-layer's own input to its output. A common mistake is adding the block's original input $X$ to both sub-layers. In the correct version, sub-layer 1 uses $X$ as residual, producing $X'$, and sub-layer 2 uses $X'$ as residual. Each sub-layer has its own residual from its own input.</span>
* <span style="font-size: 14px;">**Forgetting self-attention uses the same input for Q, K, and V.** In the encoder, Q, K, and V all come from the same $X$. This differs from decoder cross-attention where Q comes from the decoder and K, V from the encoder. Using different sources produces cross-attention, not self-attention.</span>
* <span style="font-size: 14px;">**Missing one of the two sub-layers.** Both sub-layers are essential. Without FFN, the model has only token mixing and no per-position processing. Without attention, tokens cannot interact at all.</span>
* <span style="font-size: 14px;">**Applying a causal mask in the encoder.** The encoder uses full bidirectional attention. Accidentally applying a causal (triangular) mask prevents tokens from attending to future positions, destroying the encoder's bidirectional nature.</span>
* <span style="font-size: 14px;">**Forgetting dropout before residual addition.** The original architecture applies dropout to the sub-layer output before adding the residual, as in $\text{LN}(x + \text{Dropout}(\text{SubLayer}(x)))$. Placing dropout elsewhere changes the regularization effect. The block in this problem has no dropout.</span>
* <span style="font-size: 14px;">**Using the sample variance.** The functions torch.var and torch.std divide by $d_{\text{model}} - 1$ by default. LayerNorm uses the population variance, so a manual implementation passes correction=0 or averages the squared deviations itself.</span>
* <span style="font-size: 14px;">**Reusing one pair of LayerNorm parameters.** The two LayerNorms have separate learned parameters, so the second one must use $\gamma_2$ and $\beta_2$.</span>