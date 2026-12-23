import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Compute covariance from centered data with X_centered.T @ X_centered / (N - 1)
    X = np.array(X)
    mu = np.mean(X, axis=0)
    X_center = X - mu
    cov = (X_center.T @ X_center) / (X.shape[0] - 1)

    sd = np.sqrt(np.diag(cov))

    return cov / np.outer(sd,sd.T)
    