import numpy as np

def normalize_trasform(x: np.ndarray, mu, var, gamma: np.ndarray, beta: np.ndarray, eps: float) -> np.ndarray:
    # Normalize the activations to have zero mean and unit variance
    x_hat = (x - mu) / np.sqrt(var + eps)

    # Apply the transformation: scale by gamma and shift by beta\
    # y = gamma * x_hat + beta 

    return gamma * x_hat + beta
    
def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """ 
    x = np.array(x)
    gamma = np.array(gamma)
    beta = np.array(beta)
    axes_to_reduce = tuple(i for i in range(x.ndim) if i != 1)
    batch_mean = np.mean(x, axis=axes_to_reduce, keepdims=True)
    batch_var = np.var(x, axis=axes_to_reduce, keepdims=True)
    gamma_4d = gamma.reshape(1, -1, 1, 1)
    beta_4d = beta.reshape(1, -1, 1, 1)
    
    if len(axes_to_reduce) == 1:
        y = normalize_trasform(x, batch_mean, batch_var, gamma, beta, eps)
    else:
        y = normalize_trasform(x, batch_mean, batch_var, gamma_4d, beta_4d, eps)

    return y