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

OVERALL_SUMMARY_CSV = os.path.join(
    RESULT_DIR,
    "overall_summary.csv"
)

CLASS_SUMMARY_CSV = os.path.join(
    RESULT_DIR,
    "class_summary.csv"
)

DELETION_FIGURE = os.path.join(
    RESULT_DIR,
    "deletion_auc_comparison.png"
)


# =========================
# Metric groups
# =========================

CONSISTENCY_METRICS = [
    "pearson_attention_rollout",
    "spearman_attention_rollout",
    "top20_attention_rollout",

    "pearson_attention_gradcam",
    "spearman_attention_gradcam",
    "top20_attention_gradcam",

    "pearson_rollout_gradcam",
    "spearman_rollout_gradcam",
    "top20_rollout_gradcam",
]


DELETION_METRICS = [
    "deletion_auc_attention",
    "deletion_auc_rollout",
    "deletion_auc_gradcam",
]


ALL_METRICS = (
    CONSISTENCY_METRICS
    +
    DELETION_METRICS
)


# =========================
# Helpers
# =========================

def create_overall_summary(df):
    """
    Compute overall mean, std and median for each metric.
    """

    rows = []

    for metric in ALL_METRICS:

        values = df[metric]

        rows.append({
            "metric": metric,
            "mean": values.mean(),
            "std": values.std(),
            "median": values.median(),
            "min": values.min(),
            "max": values.max(),
        })

    return pd.DataFrame(
        rows
    )


def create_class_summary(df):
    """
    Compute class-wise mean metrics.
    """

    class_summary = (
        df
        .groupby("class_name")[ALL_METRICS]
        .agg([
            "mean",
            "std"
        ])
    )

    # Flatten MultiIndex column names
    class_summary.columns = [
        f"{metric}_{stat}"
        for metric, stat
        in class_summary.columns
    ]

    class_summary = (
        class_summary
        .reset_index()
    )

    return class_summary


def print_overall_summary(summary_df):

    print()
    print(
        "=" * 80
    )

    print(
        "OVERALL SUMMARY"
    )

    print(
        "=" * 80
    )

    for _, row in summary_df.iterrows():

        print(
            f"{row['metric']:<35} "
            f"mean={row['mean']:.4f}  "
            f"std={row['std']:.4f}  "
            f"median={row['median']:.4f}"
        )


def print_key_results(summary_df):
    """
    Print a compact summary of the most important
    experiment results.
    """

    summary = summary_df.set_index(
        "metric"
    )

    print()
    print(
        "=" * 80
    )

    print(
        "KEY RESULTS"
    )

    print(
        "=" * 80
    )

    print()
    print(
        "Consistency — Spearman correlation"
    )

    print(
        "Attention vs Rollout: "
        f"{summary.loc['spearman_attention_rollout', 'mean']:.4f} "
        "± "
        f"{summary.loc['spearman_attention_rollout', 'std']:.4f}"
    )

    print(
        "Attention vs Grad-CAM: "
        f"{summary.loc['spearman_attention_gradcam', 'mean']:.4f} "
        "± "
        f"{summary.loc['spearman_attention_gradcam', 'std']:.4f}"
    )

    print(
        "Rollout vs Grad-CAM: "
        f"{summary.loc['spearman_rollout_gradcam', 'mean']:.4f} "
        "± "
        f"{summary.loc['spearman_rollout_gradcam', 'std']:.4f}"
    )

    print()
    print(
        "Consistency — Top-20% overlap"
    )

    print(
        "Attention vs Rollout: "
        f"{summary.loc['top20_attention_rollout', 'mean']:.4f} "
        "± "
        f"{summary.loc['top20_attention_rollout', 'std']:.4f}"
    )

    print(
        "Attention vs Grad-CAM: "
        f"{summary.loc['top20_attention_gradcam', 'mean']:.4f} "
        "± "
        f"{summary.loc['top20_attention_gradcam', 'std']:.4f}"
    )

    print(
        "Rollout vs Grad-CAM: "
        f"{summary.loc['top20_rollout_gradcam', 'mean']:.4f} "
        "± "
        f"{summary.loc['top20_rollout_gradcam', 'std']:.4f}"
    )

    print()
    print(
        "Faithfulness — Deletion AUC"
    )

    print(
        "Attention: "
        f"{summary.loc['deletion_auc_attention', 'mean']:.4f} "
        "± "
        f"{summary.loc['deletion_auc_attention', 'std']:.4f}"
    )

    print(
        "Rollout: "
        f"{summary.loc['deletion_auc_rollout', 'mean']:.4f} "
        "± "
        f"{summary.loc['deletion_auc_rollout', 'std']:.4f}"
    )

    print(
        "Grad-CAM: "
        f"{summary.loc['deletion_auc_gradcam', 'mean']:.4f} "
        "± "
        f"{summary.loc['deletion_auc_gradcam', 'std']:.4f}"
    )


def save_deletion_auc_figure(df):
    """
    Save a simple boxplot comparing deletion AUC
    across the three explanation methods.
    """

    plot_df = pd.DataFrame({
        "Attention": df[
            "deletion_auc_attention"
        ],

        "Rollout": df[
            "deletion_auc_rollout"
        ],

        "Grad-CAM": df[
            "deletion_auc_gradcam"
        ],
    })

    plt.figure(
        figsize=(7, 5)
    )

    plot_df.boxplot()

    plt.ylabel(
        "Deletion AUC"
    )

    plt.title(
        "Deletion AUC Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        DELETION_FIGURE,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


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

    print(
        "Classes:",
        df["class_name"].nunique()
    )

    # -------------------------
    # Overall summary
    # -------------------------

    overall_summary = create_overall_summary(
        df
    )

    overall_summary.to_csv(
        OVERALL_SUMMARY_CSV,
        index=False
    )

    # -------------------------
    # Class-wise summary
    # -------------------------

    class_summary = create_class_summary(
        df
    )

    class_summary.to_csv(
        CLASS_SUMMARY_CSV,
        index=False
    )

    # -------------------------
    # Console output
    # -------------------------

    print_overall_summary(
        overall_summary
    )

    print_key_results(
        overall_summary
    )

    # -------------------------
    # Visualization
    # -------------------------

    save_deletion_auc_figure(
        df
    )

    print()
    print(
        "=" * 80
    )

    print(
        "Saved:"
    )

    print(
        OVERALL_SUMMARY_CSV
    )

    print(
        CLASS_SUMMARY_CSV
    )

    print(
        DELETION_FIGURE
    )


if __name__ == "__main__":

    main()