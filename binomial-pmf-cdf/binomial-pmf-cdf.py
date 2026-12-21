import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    def bernoulli_trial(n, k, p):
        return (math.factorial(n)/(math.factorial(k) * math.factorial(n - k))) * p ** k * (1.0 - p) ** (n-k)
    pmf = bernoulli_trial(n, k, p)
    cdf = 0.0
    for i in range(0, k+1):
       cdf += bernoulli_trial(n, i, p)

    return {"pmf": pmf, "cdf": cdf}