import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    """
    Returns the corrected probabilities for a model trained after keeping only a fraction of the negatives.
    """
    for i, score in enumerate(p):
        p[i] = p[i] / (p[i] + ((1-p[i])/negative_keep_rate))

    return p
