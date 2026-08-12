import os

import pandas as pd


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
    "representative_cases.csv"
)


# =========================
# Selection helpers
# =========================

def select_highest_attention_rollout_agreement(df):
    """
    Select the sample with the highest
    Attention vs Rollout Spearman correlation.
    """

    index = df[
        "spearman_attention_rollout"
    ].idxmax()

    return df.loc[index]


def select_strongest_attention_gradcam_disagreement(df):
    """
    Select the sample with the lowest
    Attention vs Grad-CAM Spearman correlation.
    """

    index = df[
        "spearman_attention_gradcam"
    ].idxmin()

    return df.loc[index]


def select_largest_gradcam_faithfulness_gap(df):
    """
    Select the sample where Grad-CAM has the
    largest Deletion AUC disadvantage relative
    to Attention.

    Since lower Deletion AUC is better:

        gap =
            Grad-CAM AUC
            -
            Attention AUC

    Larger gap means Grad-CAM is less faithful
    than Attention on that sample.
    """

    gap = (
        df[
            "deletion_auc_gradcam"
        ]
        -
        df[
            "deletion_auc_attention"
        ]
    )

    index = gap.idxmax()

    row = df.loc[
        index
    ].copy()

    row[
        "gradcam_attention_auc_gap"
    ] = gap.loc[
        index
    ]

    return row


def select_highest_three_method_agreement(df):
    """
    Select the sample with the highest overall
    agreement across all three method pairs.

    We average the three Spearman correlations:

        Attention vs Rollout
        Attention vs Grad-CAM
        Rollout vs Grad-CAM
    """

    overall_agreement = (
        df[
            "spearman_attention_rollout"
        ]
        +
        df[
            "spearman_attention_gradcam"
        ]
        +
        df[
            "spearman_rollout_gradcam"
        ]
    ) / 3.0

    index = overall_agreement.idxmax()

    row = df.loc[
        index
    ].copy()

    row[
        "mean_three_method_spearman"
    ] = overall_agreement.loc[
        index
    ]

    return row


# =========================
# Main
# =========================

def main():

    if not os.path.exists(
        INPUT_CSV
    ):

        raise FileNotFoundError(
            f"Dataset result file not found: "
            f"{INPUT_CSV}"
        )

    df = pd.read_csv(
        INPUT_CSV
    )

    print(
        "Loaded samples:",
        len(df)
    )

    representative_rows = []

    # -------------------------
    # Case A
    # -------------------------

    row = select_highest_attention_rollout_agreement(
        df
    ).copy()

    row[
        "case_type"
    ] = (
        "highest_attention_rollout_agreement"
    )

    representative_rows.append(
        row
    )

    # -------------------------
    # Case B
    # -------------------------

    row = select_strongest_attention_gradcam_disagreement(
        df
    ).copy()

    row[
        "case_type"
    ] = (
        "strongest_attention_gradcam_disagreement"
    )

    representative_rows.append(
        row
    )

    # -------------------------
    # Case C
    # -------------------------

    row = select_largest_gradcam_faithfulness_gap(
        df
    ).copy()

    row[
        "case_type"
    ] = (
        "largest_gradcam_faithfulness_gap"
    )

    representative_rows.append(
        row
    )

    # -------------------------
    # Case D
    # -------------------------

    row = select_highest_three_method_agreement(
        df
    ).copy()

    row[
        "case_type"
    ] = (
        "highest_three_method_agreement"
    )

    representative_rows.append(
        row
    )

    # =========================
    # Convert to DataFrame
    # =========================

    representative_df = pd.DataFrame(
        representative_rows
    )

    # Put case_type first
    columns = [
        "case_type"
    ] + [
        column
        for column
        in representative_df.columns
        if column != "case_type"
    ]

    representative_df = representative_df[
        columns
    ]

    representative_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # =========================
    # Print results
    # =========================

    print()
    print(
        "=" * 100
    )

    print(
        "REPRESENTATIVE CASES"
    )

    print(
        "=" * 100
    )

    for _, row in representative_df.iterrows():

        print()
        print(
            row[
                "case_type"
            ]
        )

        print(
            f"  Class:      "
            f"{row['class_name']}"
        )

        print(
            f"  File:       "
            f"{row['file_name']}"
        )

        print(
            f"  Confidence: "
            f"{row['confidence']:.4f}"
        )

        print(
            "  Spearman:"
        )

        print(
            "    Attention vs Rollout: "
            f"{row['spearman_attention_rollout']:.4f}"
        )

        print(
            "    Attention vs Grad-CAM: "
            f"{row['spearman_attention_gradcam']:.4f}"
        )

        print(
            "    Rollout vs Grad-CAM: "
            f"{row['spearman_rollout_gradcam']:.4f}"
        )

        print(
            "  Deletion AUC:"
        )

        print(
            "    Attention: "
            f"{row['deletion_auc_attention']:.4f}"
        )

        print(
            "    Rollout:   "
            f"{row['deletion_auc_rollout']:.4f}"
        )

        print(
            "    Grad-CAM:  "
            f"{row['deletion_auc_gradcam']:.4f}"
        )

        if (
            "gradcam_attention_auc_gap"
            in row
            and pd.notna(
                row[
                    "gradcam_attention_auc_gap"
                ]
            )
        ):

            print(
                "  Grad-CAM − Attention AUC gap: "
                f"{row['gradcam_attention_auc_gap']:.4f}"
            )

        if (
            "mean_three_method_spearman"
            in row
            and pd.notna(
                row[
                    "mean_three_method_spearman"
                ]
            )
        ):

            print(
                "  Mean three-method Spearman: "
                f"{row['mean_three_method_spearman']:.4f}"
            )

    print()
    print(
        "=" * 100
    )

    print(
        "Saved:",
        OUTPUT_CSV
    )


if __name__ == "__main__":

    main()