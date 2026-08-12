import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr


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
    "agreement_faithfulness.csv"
)

FIGURE_PATH = os.path.join(
    RESULT_DIR,
    "agreement_faithfulness.png"
)

GAP_FIGURE_PATH = os.path.join(
    RESULT_DIR,
    "agreement_faithfulness_gap.png"
)


# =========================
# Pair definitions
# =========================

PAIR_CONFIG = {
    "Attention vs Rollout": {
        "agreement_column":
            "spearman_attention_rollout",

        "auc_a":
            "deletion_auc_attention",

        "auc_b":
            "deletion_auc_rollout",
    },

    "Attention vs Grad-CAM": {
        "agreement_column":
            "spearman_attention_gradcam",

        "auc_a":
            "deletion_auc_attention",

        "auc_b":
            "deletion_auc_gradcam",
    },

    "Rollout vs Grad-CAM": {
        "agreement_column":
            "spearman_rollout_gradcam",

        "auc_a":
            "deletion_auc_rollout",

        "auc_b":
            "deletion_auc_gradcam",
    },
}


# =========================
# Analysis
# =========================

def analyze_pair(
    df,
    pair_name,
    config
):

    agreement = df[
        config[
            "agreement_column"
        ]
    ].to_numpy(
        dtype=np.float64
    )

    auc_a = df[
        config[
            "auc_a"
        ]
    ].to_numpy(
        dtype=np.float64
    )

    auc_b = df[
        config[
            "auc_b"
        ]
    ].to_numpy(
        dtype=np.float64
    )

    average_auc = (
        auc_a
        +
        auc_b
    ) / 2.0

    auc_gap = np.abs(
        auc_a
        -
        auc_b
    )

    # Agreement vs average faithfulness
    rho_faithfulness, p_faithfulness = (
        spearmanr(
            agreement,
            average_auc
        )
    )

    # Agreement vs faithfulness difference
    rho_gap, p_gap = spearmanr(
        agreement,
        auc_gap
    )

    result = {
        "pair": pair_name,

        "agreement_mean":
            np.mean(
                agreement
            ),

        "average_auc_mean":
            np.mean(
                average_auc
            ),

        "agreement_vs_avg_auc_rho":
            rho_faithfulness,

        "agreement_vs_avg_auc_p":
            p_faithfulness,

        "agreement_vs_auc_gap_rho":
            rho_gap,

        "agreement_vs_auc_gap_p":
            p_gap,
    }

    data = {
        "agreement":
            agreement,

        "average_auc":
            average_auc,

        "auc_gap":
            auc_gap,
    }

    return result, data


# =========================
# Plot helpers
# =========================

def save_faithfulness_figure(
    pair_data
):
    """
    Scatter:
        x = pairwise explanation agreement
        y = average deletion AUC

    Lower y means stronger faithfulness.
    """

    plt.figure(
        figsize=(8, 6)
    )

    for pair_name, data in pair_data.items():

        plt.scatter(
            data[
                "agreement"
            ],
            data[
                "average_auc"
            ],
            alpha=0.75,
            label=pair_name
        )

    plt.axvline(
        0,
        linewidth=1
    )

    plt.xlabel(
        "Explanation agreement "
        "(Spearman correlation)"
    )

    plt.ylabel(
        "Mean Deletion AUC"
    )

    plt.title(
        "Explanation Agreement vs Faithfulness"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def save_gap_figure(
    pair_data
):
    """
    Scatter:
        x = pairwise explanation agreement
        y = absolute deletion AUC difference
    """

    plt.figure(
        figsize=(8, 6)
    )

    for pair_name, data in pair_data.items():

        plt.scatter(
            data[
                "agreement"
            ],
            data[
                "auc_gap"
            ],
            alpha=0.75,
            label=pair_name
        )

    plt.axvline(
        0,
        linewidth=1
    )

    plt.xlabel(
        "Explanation agreement "
        "(Spearman correlation)"
    )

    plt.ylabel(
        "Absolute Deletion AUC difference"
    )

    plt.title(
        "Explanation Agreement vs Faithfulness Gap"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        GAP_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================
# Console output
# =========================

def print_results(
    results
):

    print()
    print(
        "=" * 100
    )

    print(
        "AGREEMENT–FAITHFULNESS ANALYSIS"
    )

    print(
        "=" * 100
    )

    print()
    print(
        "Interpretation:"
    )

    print(
        "For average Deletion AUC, "
        "lower values indicate stronger faithfulness."
    )

    print(
        "Therefore, a negative correlation between "
        "agreement and average AUC means that "
        "higher agreement is associated with "
        "better faithfulness."
    )

    for result in results:

        print()
        print(
            result[
                "pair"
            ]
        )

        print(
            "  Agreement vs average Deletion AUC:"
        )

        print(
            "    Spearman rho: "
            f"{result['agreement_vs_avg_auc_rho']:.4f}"
        )

        print(
            "    p-value:      "
            f"{result['agreement_vs_avg_auc_p']:.6f}"
        )

        print(
            "  Agreement vs Deletion AUC gap:"
        )

        print(
            "    Spearman rho: "
            f"{result['agreement_vs_auc_gap_rho']:.4f}"
        )

        print(
            "    p-value:      "
            f"{result['agreement_vs_auc_gap_p']:.6f}"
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

    results = []
    pair_data = {}

    for pair_name, config in PAIR_CONFIG.items():

        result, data = analyze_pair(
            df,
            pair_name,
            config
        )

        results.append(
            result
        )

        pair_data[
            pair_name
        ] = data

    result_df = pd.DataFrame(
        results
    )

    result_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print_results(
        results
    )

    save_faithfulness_figure(
        pair_data
    )

    save_gap_figure(
        pair_data
    )

    print()
    print(
        "=" * 100
    )

    print(
        "Saved:"
    )

    print(
        OUTPUT_CSV
    )

    print(
        FIGURE_PATH
    )

    print(
        GAP_FIGURE_PATH
    )


if __name__ == "__main__":

    main()