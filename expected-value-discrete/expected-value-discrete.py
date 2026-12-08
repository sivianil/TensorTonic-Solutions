import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    # Write code here
    weighted_sum = 0.0
    for x_i, p_i in zip(x, p):
        weighted_sum += x_i * p_i 

    return weighted_sum