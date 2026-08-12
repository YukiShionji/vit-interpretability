import numpy as np

from evaluation.consistency import (
    pearson_correlation,
    spearman_correlation,
    topk_overlap,
)


RESULT_DIR = "./results"


attention = np.load(
    f"{RESULT_DIR}/cat_attention_map.npy"
)

rollout = np.load(
    f"{RESULT_DIR}/cat_attention_rollout.npy"
)

gradcam = np.load(
    f"{RESULT_DIR}/cat_gradcam.npy"
)


methods = {
    "Attention": attention,
    "Rollout": rollout,
    "Grad-CAM": gradcam,
}


method_names = list(
    methods.keys()
)


print("\nExplanation Consistency")
print("=" * 60)


for i in range(len(method_names)):

    for j in range(i + 1, len(method_names)):

        name_a = method_names[i]
        name_b = method_names[j]

        map_a = methods[name_a]
        map_b = methods[name_b]

        pearson = pearson_correlation(
            map_a,
            map_b
        )

        spearman = spearman_correlation(
            map_a,
            map_b
        )

        overlap = topk_overlap(
            map_a,
            map_b,
            ratio=0.2
        )

        print(
            f"\n{name_a} vs {name_b}"
        )

        print(
            f"  Pearson:       {pearson:.4f}"
        )

        print(
            f"  Spearman:      {spearman:.4f}"
        )

        print(
            f"  Top-20% overlap: {overlap:.4f}"
        )