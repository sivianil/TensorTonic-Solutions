import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    mu = np.mean(x)
    var = (1/(len(x) - 1)) * np.sum((x - mu) ** 2)
    return {
        "variance": var,
        "standard_deviation": np.sqrt(var),
    }