def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    encoding = []
    scores = {}
    counts = {}
    means = {}
    for category, value in zip(categories, targets):
        scores[category] = scores.get(category, 0) + value 
        counts[category] = counts.get(category, 0) + 1

    for category in categories:
        means[category] = scores[category] / counts[category]
    
    return [means[cat] for cat in categories]