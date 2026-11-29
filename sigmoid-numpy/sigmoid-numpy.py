import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    def sig(x):
        if x >= 0: return 1.0 / (1.0 + np.exp(-x))
        else:
            e = np.exp(-x)
            return 1.0 / (1.0 + e)
    x = np.array(x)
    res = np.empty_like(x, dtype=float)
    
    if np.ndim(x) == 0:
        return sig(x)
    elif np.ndim(x) == 1:
        for i in range(len(x)):
            res[i] = sig(x[i])
    else:
        for i, ls in enumerate(x):
            for j in range(len(ls)):
                res[i, j] = sig(ls[j])

    return res