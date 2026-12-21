import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    def norm_calc(mat, ord, axis):
        if axis == None:
            return np.linalg.norm(np.array(mat).flatten(), ord=ord)
        return np.linalg.norm(mat, ord=ord, axis=axis, keepdims=True)
    if norm_type == "l1":
        norms = norm_calc(matrix, 1, axis)
    elif norm_type == "l2":
        norms = norm_calc(matrix, 2, axis)
    else:
        norms = norm_calc(matrix, np.inf, axis)

    safe_norms = np.where(norms == 0, 1.0, norms)
    return matrix / safe_norms
        