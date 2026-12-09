"""Pure scoring kernel with empty-input protection."""
def weighted_salience(scores, weights):
    if not scores or not weights:
        return 0.0
    total_w = sum(weights) or 1.0
    return round(sum(s * w for s, w in zip(scores, weights)) / total_w, 4)
