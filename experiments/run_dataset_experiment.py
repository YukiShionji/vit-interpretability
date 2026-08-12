import os
import csv

import numpy as np
import torch

from models.modify_vit import get_vit_with_attention
from utils.preprocess import load_image

from explainers.attention_map import get_cls_attention
from explainers.attention_rollout import attention_rollout
from explainers.grad_cam import ViTGradCAM

from evaluation.consistency import (
    pearson_correlation,
    spearman_correlation,
    topk_overlap,
)

from evaluation.deletion import (
    deletion_curve,
    deletion_auc,
)


# =========================
# Configuration
# =========================

DATASET_DIR = "./data/imagenette_subset"
RESULT_DIR = "./results"

OUTPUT_CSV = os.path.join(
    RESULT_DIR,
    "dataset_results.csv"
)

ATTENTION_LAYER = 11

DELETE_RATIOS = np.linspace(
    0.0,
    1.0,
    11
)


# =========================
# Helpers
# =========================

def normalize_map(heatmap):
    """
    Normalize torch tensor to [0, 1].
    """

    heatmap = (
        heatmap
        .detach()
        .cpu()
    )

    min_value = heatmap.min()
    max_value = heatmap.max()

    if max_value > min_value:

        heatmap = (
            heatmap - min_value
        ) / (
            max_value - min_value
        )

    return heatmap


def collect_images(dataset_dir):
    """
    Collect all image paths and class names.
    """

    samples = []

    valid_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".JPEG",
        ".JPG",
        ".PNG",
    )

    for class_name in sorted(
        os.listdir(dataset_dir)
    ):

        class_dir = os.path.join(
            dataset_dir,
            class_name
        )

        if not os.path.isdir(
            class_dir
        ):
            continue

        for file_name in sorted(
            os.listdir(class_dir)
        ):

            if not file_name.endswith(
                valid_extensions
            ):
                continue

            image_path = os.path.join(
                class_dir,
                file_name
            )

            samples.append(
                (
                    class_name,
                    file_name,
                    image_path
                )
            )

    return samples


# =========================
# Main experiment
# =========================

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

    samples = collect_images(
        DATASET_DIR
    )

    print(
        "Total images:",
        len(samples)
    )

    # -------------------------
    # Load model once
    # -------------------------

    model = get_vit_with_attention()

    model.to(
        device
    )

    model.eval()

    # Grad-CAM object can also be reused
    gradcam = ViTGradCAM(
        model,
        model.blocks[-1]
    )

    # -------------------------
    # CSV fields
    # -------------------------

    fieldnames = [
        "class_name",
        "file_name",

        "prediction",
        "confidence",

        "pearson_attention_rollout",
        "spearman_attention_rollout",
        "top20_attention_rollout",

        "pearson_attention_gradcam",
        "spearman_attention_gradcam",
        "top20_attention_gradcam",

        "pearson_rollout_gradcam",
        "spearman_rollout_gradcam",
        "top20_rollout_gradcam",

        "deletion_auc_attention",
        "deletion_auc_rollout",
        "deletion_auc_gradcam",
    ]

    rows = []

    # =========================
    # Process each image
    # =========================

    for index, (
        class_name,
        file_name,
        image_path
    ) in enumerate(
        samples,
        start=1
    ):

        print()
        print(
            f"[{index}/{len(samples)}]"
        )

        print(
            class_name,
            file_name
        )

        image_tensor = load_image(
            image_path
        ).to(device)

        # -------------------------
        # Prediction + Attention
        # -------------------------

        with torch.no_grad():

            output = model(
                image_tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )

            prediction = torch.argmax(
                output,
                dim=1
            ).item()

            confidence = probabilities[
                0,
                prediction
            ].item()

        # -------------------------
        # Attention Map
        # -------------------------

        attention = (
            model
            .blocks[ATTENTION_LAYER]
            .attn
            .attn_map
        )

        attention_map = get_cls_attention(
            attention
        )

        attention_map = normalize_map(
            attention_map
        )

        # -------------------------
        # Attention Rollout
        # -------------------------

        attentions = [
            block.attn.attn_map
            for block in model.blocks
        ]

        rollout_map = attention_rollout(
            attentions
        )

        rollout_map = normalize_map(
            rollout_map
        )

        # -------------------------
        # Grad-CAM
        # -------------------------

        gradcam_map = gradcam.generate(
            image_tensor,
            target_class=prediction
        )

        gradcam_map = normalize_map(
            gradcam_map
        )

        # Convert maps to NumPy
        attention_np = (
            attention_map
            .numpy()
        )

        rollout_np = (
            rollout_map
            .numpy()
        )

        gradcam_np = (
            gradcam_map
            .numpy()
        )

        # =========================
        # Consistency metrics
        # =========================

        pearson_ar = pearson_correlation(
            attention_np,
            rollout_np
        )

        spearman_ar = spearman_correlation(
            attention_np,
            rollout_np
        )

        top_ar = topk_overlap(
            attention_np,
            rollout_np,
            ratio=0.2
        )

        pearson_ag = pearson_correlation(
            attention_np,
            gradcam_np
        )

        spearman_ag = spearman_correlation(
            attention_np,
            gradcam_np
        )

        top_ag = topk_overlap(
            attention_np,
            gradcam_np,
            ratio=0.2
        )

        pearson_rg = pearson_correlation(
            rollout_np,
            gradcam_np
        )

        spearman_rg = spearman_correlation(
            rollout_np,
            gradcam_np
        )

        top_rg = topk_overlap(
            rollout_np,
            gradcam_np,
            ratio=0.2
        )

        # =========================
        # Deletion evaluation
        # =========================

        ratios, probs_attention = deletion_curve(
            model=model,
            image_tensor=image_tensor,
            explanation_map=attention_np,
            target_class=prediction,
            ratios=DELETE_RATIOS,
            patch_size=16,
            baseline=0.0,
        )

        auc_attention = deletion_auc(
            ratios,
            probs_attention
        )

        ratios, probs_rollout = deletion_curve(
            model=model,
            image_tensor=image_tensor,
            explanation_map=rollout_np,
            target_class=prediction,
            ratios=DELETE_RATIOS,
            patch_size=16,
            baseline=0.0,
        )

        auc_rollout = deletion_auc(
            ratios,
            probs_rollout
        )

        ratios, probs_gradcam = deletion_curve(
            model=model,
            image_tensor=image_tensor,
            explanation_map=gradcam_np,
            target_class=prediction,
            ratios=DELETE_RATIOS,
            patch_size=16,
            baseline=0.0,
        )

        auc_gradcam = deletion_auc(
            ratios,
            probs_gradcam
        )

        # =========================
        # Save one row
        # =========================

        row = {
            "class_name": class_name,
            "file_name": file_name,

            "prediction": prediction,
            "confidence": confidence,

            "pearson_attention_rollout": pearson_ar,
            "spearman_attention_rollout": spearman_ar,
            "top20_attention_rollout": top_ar,

            "pearson_attention_gradcam": pearson_ag,
            "spearman_attention_gradcam": spearman_ag,
            "top20_attention_gradcam": top_ag,

            "pearson_rollout_gradcam": pearson_rg,
            "spearman_rollout_gradcam": spearman_rg,
            "top20_rollout_gradcam": top_rg,

            "deletion_auc_attention": auc_attention,
            "deletion_auc_rollout": auc_rollout,
            "deletion_auc_gradcam": auc_gradcam,
        }

        rows.append(
            row
        )

        print(
            f"Confidence: {confidence:.4f}"
        )

        print(
            "Deletion AUC:"
        )

        print(
            f"  Attention = {auc_attention:.4f}"
        )

        print(
            f"  Rollout   = {auc_rollout:.4f}"
        )

        print(
            f"  Grad-CAM  = {auc_gradcam:.4f}"
        )

        # -------------------------
        # Save incrementally
        # -------------------------

        with open(
            OUTPUT_CSV,
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(
                rows
            )

        print(
            "Progress saved."
        )

    print()
    print(
        "=" * 60
    )

    print(
        "Dataset experiment completed."
    )

    print(
        "Saved:",
        OUTPUT_CSV
    )


if __name__ == "__main__":

    main()