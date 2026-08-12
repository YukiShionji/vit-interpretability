import os

import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Configuration
# =========================

RESULT_DIR = "./results"

INPUT_CSV = os.path.join(
    RESULT_DIR,
    "dataset_results.csv"
)

CLASS_ANALYSIS_CSV = os.path.join(
    RESULT_DIR,
    "class_analysis.csv"
)

DELETION_FIGURE = os.path.join(
    RESULT_DIR,
    "class_deletion_auc.png"
)

SPEARMAN_FIGURE = os.path.join(
    RESULT_DIR,
    "class_spearman_comparison.png"
)


# =========================
# Metrics
# =========================

CONSISTENCY_METRICS = [
    "spearman_attention_rollout",
    "spearman_attention_gradcam",
    "spearman_rollout_gradcam",

    "top20_attention_rollout",
    "top20_attention_gradcam",
    "top20_rollout_gradcam",
]


DELETION_METRICS = [
    "deletion_auc_attention",
    "deletion_auc_rollout",
    "deletion_auc_gradcam",
]


# =========================
# Class summary
# =========================

def create_class_analysis(df):
    """
    Compute class-wise mean and std for the main metrics.
    """

    rows = []

    for class_name, group in df.groupby(
        "class_name"
    ):

        row = {
            "class_name": class_name,
            "num_samples": len(group),
        }

        for metric in (
            CONSISTENCY_METRICS
            +
            DELETION_METRICS
        ):

            row[
                f"{metric}_mean"
            ] = group[
                metric
            ].mean()

            row[
                f"{metric}_std"
            ] = group[
                metric
            ].std()

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


# =========================
# Console output
# =========================

def print_class_summary(
    summary_df
):

    print()
    print(
        "=" * 100
    )

    print(
        "CLASS-WISE ANALYSIS"
    )

    print(
        "=" * 100
    )

    for _, row in summary_df.iterrows():

        class_name = row[
            "class_name"
        ]

        print()
        print(
            f"[{class_name}]"
        )

        print(
            "Spearman:"
        )

        print(
            "  Attention vs Rollout: "
            f"{row['spearman_attention_rollout_mean']:.4f} "
            "± "
            f"{row['spearman_attention_rollout_std']:.4f}"
        )

        print(
            "  Attention vs Grad-CAM: "
            f"{row['spearman_attention_gradcam_mean']:.4f} "
            "± "
            f"{row['spearman_attention_gradcam_std']:.4f}"
        )

        print(
            "  Rollout vs Grad-CAM: "
            f"{row['spearman_rollout_gradcam_mean']:.4f} "
            "± "
            f"{row['spearman_rollout_gradcam_std']:.4f}"
        )

        print(
            "Deletion AUC:"
        )

        print(
            "  Attention: "
            f"{row['deletion_auc_attention_mean']:.4f} "
            "± "
            f"{row['deletion_auc_attention_std']:.4f}"
        )

        print(
            "  Rollout:   "
            f"{row['deletion_auc_rollout_mean']:.4f} "
            "± "
            f"{row['deletion_auc_rollout_std']:.4f}"
        )

        print(
            "  Grad-CAM:  "
            f"{row['deletion_auc_gradcam_mean']:.4f} "
            "± "
            f"{row['deletion_auc_gradcam_std']:.4f}"
        )


# =========================
# Visualization
# =========================

def save_deletion_figure(
    summary_df
):

    classes = summary_df[
        "class_name"
    ]

    x = list(
        range(
            len(classes)
        )
    )

    width = 0.25

    attention = summary_df[
        "deletion_auc_attention_mean"
    ]

    rollout = summary_df[
        "deletion_auc_rollout_mean"
    ]

    gradcam = summary_df[
        "deletion_auc_gradcam_mean"
    ]

    plt.figure(
        figsize=(11, 6)
    )

    plt.bar(
        [
            i - width
            for i in x
        ],
        attention,
        width=width,
        label="Attention"
    )

    plt.bar(
        x,
        rollout,
        width=width,
        label="Rollout"
    )

    plt.bar(
        [
            i + width
            for i in x
        ],
        gradcam,
        width=width,
        label="Grad-CAM"
    )

    plt.xticks(
        x,
        classes,
        rotation=30,
        ha="right"
    )

    plt.ylabel(
        "Mean Deletion AUC"
    )

    plt.title(
        "Class-wise Deletion AUC"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        DELETION_FIGURE,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def save_spearman_figure(
    summary_df
):

    classes = summary_df[
        "class_name"
    ]

    x = list(
        range(
            len(classes)
        )
    )

    width = 0.25

    attention_rollout = summary_df[
        "spearman_attention_rollout_mean"
    ]

    attention_gradcam = summary_df[
        "spearman_attention_gradcam_mean"
    ]

    rollout_gradcam = summary_df[
        "spearman_rollout_gradcam_mean"
    ]

    plt.figure(
        figsize=(11, 6)
    )

    plt.bar(
        [
            i - width
            for i in x
        ],
        attention_rollout,
        width=width,
        label="Attention vs Rollout"
    )

    plt.bar(
        x,
        attention_gradcam,
        width=width,
        label="Attention vs Grad-CAM"
    )

    plt.bar(
        [
            i + width
            for i in x
        ],
        rollout_gradcam,
        width=width,
        label="Rollout vs Grad-CAM"
    )

    plt.axhline(
        0,
        linewidth=1
    )

    plt.xticks(
        x,
        classes,
        rotation=30,
        ha="right"
    )

    plt.ylabel(
        "Mean Spearman correlation"
    )

    plt.title(
        "Class-wise Explanation Consistency"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        SPEARMAN_FIGURE,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================
# Additional diagnostics
# =========================

def print_best_method_by_class(
    summary_df
):
    """
    Print which method achieves the lowest mean deletion AUC
    for each class.
    """

    print()
    print(
        "=" * 100
    )

    print(
        "BEST DELETION METHOD BY CLASS"
    )

    print(
        "=" * 100
    )

    for _, row in summary_df.iterrows():

        aucs = {
            "Attention":
                row[
                    "deletion_auc_attention_mean"
                ],

            "Rollout":
                row[
                    "deletion_auc_rollout_mean"
                ],

            "Grad-CAM":
                row[
                    "deletion_auc_gradcam_mean"
                ],
        }

        best_method = min(
            aucs,
            key=aucs.get
        )

        print(
            f"{row['class_name']:<20} "
            f"{best_method:<10} "
            f"AUC={aucs[best_method]:.4f}"
        )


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

    print(
        "Classes:",
        df[
            "class_name"
        ].nunique()
    )

    summary_df = create_class_analysis(
        df
    )

    summary_df.to_csv(
        CLASS_ANALYSIS_CSV,
        index=False
    )

    print_class_summary(
        summary_df
    )

    print_best_method_by_class(
        summary_df
    )

    save_deletion_figure(
        summary_df
    )

    save_spearman_figure(
        summary_df
    )

    print()
    print(
        "=" * 100
    )

    print(
        "Saved:"
    )

    print(
        CLASS_ANALYSIS_CSV
    )

    print(
        DELETION_FIGURE
    )

    print(
        SPEARMAN_FIGURE
    )


if __name__ == "__main__":

    main()