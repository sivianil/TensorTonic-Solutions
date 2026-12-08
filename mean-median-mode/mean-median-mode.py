from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    mu = np.mean(x)
    sorted_x = np.sort(x)
    counts = Counter(x)
    highest_freq = max(counts.values())
    mode = min(value for value, count in counts.items() if count == highest_freq)

    return {
        "mean": mu,
        "median": np.median(x),
        "mode": float(mode),
    }