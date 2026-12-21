def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    encoding = [0] * len(categories)
    scores = {}
    counts = {}
    for category, value in zip(categories, targets):
        scores[category] = scores.get(category, 0) + value 
        counts[category] = counts.get(category, 0) + 1

    for i, category in enumerate(categories):
        encoding[i] = scores[category] / counts[category]
        
    print(encoding)
    return encoding