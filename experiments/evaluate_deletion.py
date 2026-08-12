import os

import numpy as np
import torch
import matplotlib.pyplot as plt

from models.modify_vit import get_vit_with_attention
from utils.preprocess import load_image

from evaluation.deletion import (
    deletion_curve,
    deletion_auc
)


IMAGE_PATH = "./sample_images/cat.jpg"
RESULT_DIR = "./results"


def main():

    os.makedirs(
        RESULT_DIR,
        exist_ok=True
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "Device:",
        device
    )

    # -------------------------
    # Load model
    # -------------------------

    model = get_vit_with_attention()

    model.to(device)
    model.eval()

    # -------------------------
    # Load image
    # -------------------------

    image_tensor = load_image(
        IMAGE_PATH
    ).to(device)

    # -------------------------
    # Original prediction
    # -------------------------

    with torch.no_grad():

        output = model(
            image_tensor
        )

        target_class = torch.argmax(
            output,
            dim=1
        ).item()

        original_probability = torch.softmax(
            output,
            dim=1
        )[0, target_class].item()

    print(
        "Target class:",
        target_class
    )

    print(
        "Original probability:",
        f"{original_probability:.4f}"
    )

    # -------------------------
    # Load explanation maps
    # -------------------------

    explanation_maps = {
        "Attention": np.load(
            f"{RESULT_DIR}/cat_attention_map.npy"
        ),

        "Rollout": np.load(
            f"{RESULT_DIR}/cat_attention_rollout.npy"
        ),

        "Grad-CAM": np.load(
            f"{RESULT_DIR}/cat_gradcam.npy"
        )
    }

    ratios = np.linspace(
        0.0,
        1.0,
        11
    )

    results = {}

    # -------------------------
    # Evaluate each method
    # -------------------------

    for method_name, explanation_map in explanation_maps.items():

        curve_ratios, probabilities = deletion_curve(
            model=model,
            image_tensor=image_tensor,
            explanation_map=explanation_map,
            target_class=target_class,
            ratios=ratios,
            patch_size=16,
            baseline=0.0
        )

        auc = deletion_auc(
            curve_ratios,
            probabilities
        )

        results[
            method_name
        ] = {
            "ratios": curve_ratios,
            "probabilities": probabilities,
            "auc": auc
        }

        print()
        print(
            method_name
        )

        print(
            "Deletion AUC:",
            f"{auc:.4f}"
        )

        print(
            "Probabilities:",
            np.round(
                probabilities,
                4
            )
        )

    # -------------------------
    # Plot deletion curves
    # -------------------------

    plt.figure(
        figsize=(7, 5)
    )

    for method_name, result in results.items():

        plt.plot(
            result["ratios"],
            result["probabilities"],
            marker="o",
            label=(
                f"{method_name} "
                f"(AUC={result['auc']:.3f})"
            )
        )

    plt.xlabel(
        "Fraction of deleted patches"
    )

    plt.ylabel(
        "Target class probability"
    )

    plt.title(
        "Deletion Test"
    )

    plt.ylim(
        0,
        1
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    save_path = os.path.join(
        RESULT_DIR,
        "cat_deletion_curve.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print()
    print(
        "Saved:",
        save_path
    )


if __name__ == "__main__":

    main()