import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    def sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    x = np.asarray(x, dtype=float)
    
    return sig(x)