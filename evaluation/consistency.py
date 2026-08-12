import numpy as np


def pearson_correlation(map_a, map_b):
    """
    Pearson correlation between two explanation maps.
    """

    a = np.asarray(map_a).flatten()
    b = np.asarray(map_b).flatten()

    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0

    return float(
        np.corrcoef(a, b)[0, 1]
    )


def _rank_data(values):
    """
    Convert values into ranks.

    Simple NumPy implementation to avoid adding scipy
    as a dependency.
    """

    values = np.asarray(values)

    order = np.argsort(values)

    ranks = np.empty(
        len(values),
        dtype=np.float64
    )

    ranks[order] = np.arange(
        len(values),
        dtype=np.float64
    )

    return ranks


def spearman_correlation(map_a, map_b):
    """
    Spearman rank correlation between two explanation maps.
    """

    a = np.asarray(map_a).flatten()
    b = np.asarray(map_b).flatten()

    rank_a = _rank_data(a)
    rank_b = _rank_data(b)

    return pearson_correlation(
        rank_a,
        rank_b
    )


def topk_overlap(map_a, map_b, ratio=0.2):
    """
    Fraction of shared patches among the top-k most
    important patches.

    ratio=0.2 means top 20%.
    """

    a = np.asarray(map_a).flatten()
    b = np.asarray(map_b).flatten()

    if len(a) != len(b):
        raise ValueError(
            "Explanation maps must have the same size."
        )

    k = max(
        1,
        int(len(a) * ratio)
    )

    top_a = set(
        np.argpartition(a, -k)[-k:]
    )

    top_b = set(
        np.argpartition(b, -k)[-k:]
    )

    intersection = len(
        top_a.intersection(top_b)
    )

    return intersection / k