import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    pmf = []
    for value in x:
        if value == 1:
            pmf.append(p)
        else:
            pmf.append(1 - p)

    return {
        "pmf": pmf,
        "mean": p,
        "variance": p*(1-p),
    }