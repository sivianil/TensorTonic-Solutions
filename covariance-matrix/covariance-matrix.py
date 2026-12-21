import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    X = np.array(X)
    mu = np.mean(X, axis=0)
    X_center = X - mu
    cov = (X_center.T @ X_center) / (X.shape[0] - 1)

    return cov 
    