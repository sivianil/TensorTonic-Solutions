import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    def normalize(values):
        sum = 0.0
        for val in values:
            sum += val 
        mu = sum / len(values)
        sum_sq = 0.0
        for val in values:
            sum_sq += (val - mu) ** 2
        sd = math.sqrt(sum_sq / len(values))

        if sd <= eps:
            return [0.0 for val in values]
        return [(val - mu) / sd for val in values]

    if not isinstance(X[0], list):
        return np.array(normalize(X))
    if axis == 1:
        return np.array([normalize(slice) for slice in X])

    res = [[0.0] * len(X[0]) for slice in X]
    for j in range(len(X[0])):
        col = normalize([slice[j] for slice in X])
        for i in range(len(X)):
            res[i][j] = col[i]
    return np.array(res)
    