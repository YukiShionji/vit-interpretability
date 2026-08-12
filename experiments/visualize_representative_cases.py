import os

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image

from models.modify_vit import get_vit_with_attention
from utils.preprocess import load_image

from explainers.attention_map import get_cls_attention
from explainers.attention_rollout import attention_rollout
from explainers.grad_cam import ViTGradCAM


# =========================
# Configuration
# =========================

DATASET_DIR = "./data/imagenette_subset"
RESULT_DIR = "./results"

CASE_CSV = os.path.join(
    RESULT_DIR,
    "representative_cases.csv"
)

OUTPUT_DIR = os.path.join(
    RESULT_DIR,
    "representative_cases"
)

ATTENTION_LAYER = 11


# =========================
# Utilities
# =========================

def normalize_map(heatmap):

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


def resize_heatmap(
    heatmap,
    size=(224, 224)
):

    array = (
        heatmap
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    image = Image.fromarray(
        array
    )

    image = image.resize(
        size,
        Image.Resampling.BICUBIC
    )

    return np.array(
        image
    )


def load_original_image(
    image_path
):

    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        (224, 224)
    )

    return np.array(
        image
    )


def safe_name(text):

    return (
        str(text)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )


# =========================
# Visualization
# =========================

def save_comparison(
    original_image,
    attention_map,
    rollout_map,
    gradcam_map,
    case_type,
    class_name,
    file_name,
    confidence,
    spearman_ar,
    spearman_ag,
    spearman_rg,
    auc_attention,
    auc_rollout,
    auc_gradcam,
    save_path
):

    attention_vis = resize_heatmap(
        attention_map
    )

    rollout_vis = resize_heatmap(
        rollout_map
    )

    gradcam_vis = resize_heatmap(
        gradcam_map
    )

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16, 4)
    )

    # Original
    axes[0].imshow(
        original_image
    )

    axes[0].set_title(
        "Original"
    )

    axes[0].axis(
        "off"
    )

    # Attention
    axes[1].imshow(
        original_image
    )

    axes[1].imshow(
        attention_vis,
        cmap="jet",
        alpha=0.45
    )

    axes[1].set_title(
        "Attention Map\n"
        f"AUC={auc_attention:.3f}"
    )

    axes[1].axis(
        "off"
    )

    # Rollout
    axes[2].imshow(
        original_image
    )

    axes[2].imshow(
        rollout_vis,
        cmap="jet",
        alpha=0.45
    )

    axes[2].set_title(
        "Attention Rollout\n"
        f"AUC={auc_rollout:.3f}"
    )

    axes[2].axis(
        "off"
    )

    # Grad-CAM
    axes[3].imshow(
        original_image
    )

    axes[3].imshow(
        gradcam_vis,
        cmap="jet",
        alpha=0.45
    )

    axes[3].set_title(
        "Grad-CAM\n"
        f"AUC={auc_gradcam:.3f}"
    )

    axes[3].axis(
        "off"
    )

    fig.suptitle(
        (
            f"{case_type}\n"
            f"{class_name} | {file_name} | "
            f"confidence={confidence:.3f}\n"
            f"Spearman: "
            f"A-R={spearman_ar:.3f}, "
            f"A-G={spearman_ag:.3f}, "
            f"R-G={spearman_rg:.3f}"
        ),
        fontsize=12
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================
# Main
# =========================

def main():

    if not os.path.exists(
        CASE_CSV
    ):

        raise FileNotFoundError(
            f"Representative case file not found: "
            f"{CASE_CSV}"
        )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    cases = pd.read_csv(
        CASE_CSV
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

    print(
        "Cases:",
        len(cases)
    )

    # Load model once
    model = get_vit_with_attention()

    model.to(
        device
    )

    model.eval()

    gradcam = ViTGradCAM(
        model,
        model.blocks[-1]
    )

    for index, row in cases.iterrows():

        case_type = row[
            "case_type"
        ]

        class_name = row[
            "class_name"
        ]

        file_name = row[
            "file_name"
        ]

        image_path = os.path.join(
            DATASET_DIR,
            class_name,
            file_name
        )

        print()
        print(
            f"[{index + 1}/{len(cases)}]"
        )

        print(
            case_type
        )

        print(
            image_path
        )

        if not os.path.exists(
            image_path
        ):

            print(
                "Image not found, skipping."
            )

            continue

        image_tensor = load_image(
            image_path
        ).to(device)

        original_image = load_original_image(
            image_path
        )

        # -------------------------
        # Attention forward
        # -------------------------

        with torch.no_grad():

            output = model(
                image_tensor
            )

            prediction = torch.argmax(
                output,
                dim=1
            ).item()

        # -------------------------
        # Attention map
        # -------------------------

        attention = (
            model
            .blocks[ATTENTION_LAYER]
            .attn
            .attn_map
        )

        attention_map = normalize_map(
            get_cls_attention(
                attention
            )
        )

        # -------------------------
        # Rollout
        # -------------------------

        attentions = [
            block.attn.attn_map
            for block in model.blocks
        ]

        rollout_map = normalize_map(
            attention_rollout(
                attentions
            )
        )

        # -------------------------
        # Grad-CAM
        # -------------------------

        gradcam_map = normalize_map(
            gradcam.generate(
                image_tensor,
                target_class=prediction
            )
        )

        # -------------------------
        # Save
        # -------------------------

        save_name = (
            f"{index + 1:02d}_"
            f"{safe_name(case_type)}_"
            f"{safe_name(class_name)}.png"
        )

        save_path = os.path.join(
            OUTPUT_DIR,
            save_name
        )

        save_comparison(
            original_image=original_image,
            attention_map=attention_map,
            rollout_map=rollout_map,
            gradcam_map=gradcam_map,

            case_type=case_type,
            class_name=class_name,
            file_name=file_name,

            confidence=row[
                "confidence"
            ],

            spearman_ar=row[
                "spearman_attention_rollout"
            ],

            spearman_ag=row[
                "spearman_attention_gradcam"
            ],

            spearman_rg=row[
                "spearman_rollout_gradcam"
            ],

            auc_attention=row[
                "deletion_auc_attention"
            ],

            auc_rollout=row[
                "deletion_auc_rollout"
            ],

            auc_gradcam=row[
                "deletion_auc_gradcam"
            ],

            save_path=save_path
        )

        print(
            "Prediction:",
            prediction
        )

        print(
            "Saved:",
            save_path
        )

    print()
    print(
        "=" * 80
    )

    print(
        "Representative-case visualization completed."
    )

    print(
        "Output directory:",
        OUTPUT_DIR
    )


if __name__ == "__main__":

    main()