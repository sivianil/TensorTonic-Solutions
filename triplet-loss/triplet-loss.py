import numpy as np

def triplet_loss(anchor: list, positive: list, negative: list, margin: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    anchor = np.array(anchor)
    positive = np.array(positive)
    negative = np.array(negative)
    a_ndim = anchor.ndim
    p_ndim = positive.ndim
    n_ndim = negative.ndim
    if not (a_ndim == p_ndim and p_ndim == n_ndim):
        raise RuntimeError(
            f"The anchor, positive, and negative tensors are expected to have "
            f"the same number of dimensions, but got: anchor {a_dim}D, "
            f"positive {p_dim}D, and negative {n_dim}D inputs"
        )

    # distance function: compute euclidean distance 
    axis_to_reduce = None if a_ndim == 1 else 1
    dist_pos = np.sum((anchor - positive) ** 2, axis=axis_to_reduce)
    dist_neg = np.sum((anchor - negative) ** 2, axis=axis_to_reduce)

    loss = np.maximum(margin + dist_pos - dist_neg, 0.0)

    return np.mean(loss)