import os

import pandas as pd

from evaluation.statistical_tests import (
    compare_pairs
)


# =========================
# Configuration
# =========================

RESULT_DIR = "./results"

INPUT_CSV = os.path.join(
    RESULT_DIR,
    "dataset_results.csv"
)

OUTPUT_CSV = os.path.join(
    RESULT_DIR,
    "statistical_tests.csv"
)


# =========================
# Main
# =========================

def main():

    if not os.path.exists(
        INPUT_CSV
    ):

        raise FileNotFoundError(
            f"Result file not found: "
            f"{INPUT_CSV}"
        )

    df = pd.read_csv(
        INPUT_CSV
    )

    print(
        "Loaded samples:",
        len(df)
    )

    method_values = {
        "Attention": df[
            "deletion_auc_attention"
        ].values,

        "Rollout": df[
            "deletion_auc_rollout"
        ].values,

        "Grad-CAM": df[
            "deletion_auc_gradcam"
        ].values,
    }

    results = compare_pairs(
        method_values
    )

    result_df = pd.DataFrame(
        results
    )

    result_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print()
    print(
        "=" * 80
    )

    print(
        "WILCOXON SIGNED-RANK TEST"
    )

    print(
        "=" * 80
    )

    for result in results:

        method_a = result[
            "method_a"
        ]

        method_b = result[
            "method_b"
        ]

        statistic = result[
            "statistic"
        ]

        p_value = result[
            "p_value"
        ]

        corrected_p = result[
            "p_value_holm"
        ]

        effect_size = result[
            "effect_size"
        ]

        print()
        print(
            f"{method_a} vs {method_b}"
        )

        print(
            f"  Wilcoxon statistic: "
            f"{statistic:.4f}"
        )

        print(
            f"  Raw p-value:        "
            f"{p_value:.6f}"
        )

        print(
            f"  Holm p-value:       "
            f"{corrected_p:.6f}"
        )

        print(
            f"  Effect size:        "
            f"{effect_size:.4f}"
        )

        if corrected_p < 0.05:

            print(
                "  Significant:        Yes"
            )

        else:

            print(
                "  Significant:        No"
            )

    print()
    print(
        "=" * 80
    )

    print(
        "Effect-size direction"
    )

    print(
        "=" * 80
    )

    print(
        "Positive effect size:"
    )

    print(
        "  method A has higher Deletion AUC "
        "than method B on average."
    )

    print()

    print(
        "Negative effect size:"
    )

    print(
        "  method A has lower Deletion AUC "
        "than method B on average."
    )

    print()

    print(
        "Since lower Deletion AUC is better,"
    )

    print(
        "a negative effect size favors method A."
    )

    print()
    print(
        "Saved:",
        OUTPUT_CSV
    )


if __name__ == "__main__":

    main()