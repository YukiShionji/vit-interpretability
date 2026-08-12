import numpy as np

from scipy.stats import wilcoxon


def wilcoxon_test(values_a, values_b):
    """
    Paired Wilcoxon signed-rank test.

    Args:
        values_a:
            array-like

        values_b:
            array-like

    Returns:
        statistic
        p_value
    """

    a = np.asarray(
        values_a,
        dtype=np.float64
    )

    b = np.asarray(
        values_b,
        dtype=np.float64
    )

    if len(a) != len(b):
        raise ValueError(
            "Paired samples must have the same length."
        )

    statistic, p_value = wilcoxon(
        a,
        b,
        alternative="two-sided"
    )

    return (
        float(statistic),
        float(p_value)
    )


def paired_effect_size(values_a, values_b):
    """
    Simple paired standardized mean difference.

    Effect size is computed using the differences:

        d = mean(a - b) / std(a - b)

    Positive:
        values_a > values_b on average

    Negative:
        values_a < values_b on average
    """

    a = np.asarray(
        values_a,
        dtype=np.float64
    )

    b = np.asarray(
        values_b,
        dtype=np.float64
    )

    differences = (
        a - b
    )

    std = differences.std(
        ddof=1
    )

    if std == 0:

        return 0.0

    effect_size = (
        differences.mean()
        /
        std
    )

    return float(
        effect_size
    )


def holm_correction(p_values):
    """
    Holm-Bonferroni multiple-comparison correction.

    Args:
        p_values:
            list or array of raw p-values

    Returns:
        corrected p-values
        in the original order
    """

    p_values = np.asarray(
        p_values,
        dtype=np.float64
    )

    n = len(
        p_values
    )

    order = np.argsort(
        p_values
    )

    sorted_p = p_values[
        order
    ]

    corrected_sorted = np.zeros(
        n,
        dtype=np.float64
    )

    running_max = 0.0

    for i, p_value in enumerate(
        sorted_p
    ):

        corrected = (
            (n - i)
            *
            p_value
        )

        corrected = min(
            corrected,
            1.0
        )

        running_max = max(
            running_max,
            corrected
        )

        corrected_sorted[
            i
        ] = running_max

    corrected = np.empty(
        n,
        dtype=np.float64
    )

    corrected[
        order
    ] = corrected_sorted

    return corrected


def compare_pairs(
    method_values
):
    """
    Pairwise statistical comparison.

    Args:
        method_values:
            dict such as:

            {
                "Attention": values,
                "Rollout": values,
                "Grad-CAM": values,
            }

    Returns:
        list of dictionaries
    """

    method_names = list(
        method_values.keys()
    )

    results = []

    raw_p_values = []

    for i in range(
        len(method_names)
    ):

        for j in range(
            i + 1,
            len(method_names)
        ):

            name_a = method_names[
                i
            ]

            name_b = method_names[
                j
            ]

            values_a = method_values[
                name_a
            ]

            values_b = method_values[
                name_b
            ]

            statistic, p_value = wilcoxon_test(
                values_a,
                values_b
            )

            effect_size = paired_effect_size(
                values_a,
                values_b
            )

            result = {
                "method_a": name_a,
                "method_b": name_b,
                "statistic": statistic,
                "p_value": p_value,
                "effect_size": effect_size,
            }

            results.append(
                result
            )

            raw_p_values.append(
                p_value
            )

    corrected_p_values = holm_correction(
        raw_p_values
    )

    for result, corrected_p in zip(
        results,
        corrected_p_values
    ):

        result[
            "p_value_holm"
        ] = float(
            corrected_p
        )

    return results