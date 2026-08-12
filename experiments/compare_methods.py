import os

import torch
import numpy as np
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

IMAGE_PATH = "./sample_images/cat.jpg"
RESULT_DIR = "./results"

ATTENTION_LAYER = 11


# =========================
# Utility
# =========================

def resize_heatmap(heatmap, size=(224, 224)):
    """
    Resize a 14x14 explanation map to image resolution.

    Args:
        heatmap:
            torch.Tensor, shape [14, 14]

    Returns:
        numpy.ndarray, shape [224, 224]
    """

    heatmap = heatmap.detach().cpu().numpy()

    heatmap_image = Image.fromarray(
        heatmap.astype(np.float32)
    )

    heatmap_image = heatmap_image.resize(
        size,
        Image.Resampling.BICUBIC
    )

    return np.array(heatmap_image)


def load_original_image(image_path):
    """
    Load the original image and resize it to 224x224.
    """

    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        (224, 224)
    )

    return np.array(image)


def normalize_map(heatmap):
    """
    Normalize explanation map into [0, 1].
    """

    heatmap = heatmap.detach().cpu()

    min_value = heatmap.min()
    max_value = heatmap.max()

    if max_value > min_value:
        heatmap = (
            heatmap - min_value
        ) / (
            max_value - min_value
        )

    return heatmap


# =========================
# Main Experiment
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

    original_image = load_original_image(
        IMAGE_PATH
    )

    # -------------------------
    # Forward prediction
    # -------------------------

    with torch.no_grad():

        output = model(
            image_tensor
        )

    prediction = torch.argmax(
        output,
        dim=1
    ).item()

    probability = torch.softmax(
        output,
        dim=1
    )[0, prediction].item()

    print(
        "Prediction:",
        prediction
    )

    print(
        "Confidence:",
        f"{probability:.4f}"
    )

    # =========================
    # 1. Attention Map
    # =========================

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

    print(
        "Attention Map:",
        attention_map.shape
    )

    # =========================
    # 2. Attention Rollout
    # =========================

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

    print(
        "Attention Rollout:",
        rollout_map.shape
    )

    # =========================
    # 3. Grad-CAM
    # =========================

    target_layer = model.blocks[-1]

    gradcam = ViTGradCAM(
        model,
        target_layer
    )

    gradcam_map = gradcam.generate(
        image_tensor,
        target_class=prediction
    )

    gradcam_map = normalize_map(
        gradcam_map
    )

    print(
        "Grad-CAM:",
        gradcam_map.shape
    )

    # =========================
    # Save raw explanation maps
    # =========================

    np.save(
        os.path.join(
            RESULT_DIR,
            "cat_attention_map.npy"
        ),
        attention_map.numpy()
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "cat_attention_rollout.npy"
        ),
        rollout_map.numpy()
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "cat_gradcam.npy"
        ),
        gradcam_map.numpy()
    )

    print(
        "Saved raw maps (.npy)"
    )

    # =========================
    # Resize for visualization
    # =========================

    attention_vis = resize_heatmap(
        attention_map
    )

    rollout_vis = resize_heatmap(
        rollout_map
    )

    gradcam_vis = resize_heatmap(
        gradcam_map
    )

    # =========================
    # Comparison visualization
    # =========================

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
        f"Attention Map\nLayer {ATTENTION_LAYER}"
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
        "Attention Rollout"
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
        "Grad-CAM"
    )

    axes[3].axis(
        "off"
    )

    plt.tight_layout()

    save_path = os.path.join(
        RESULT_DIR,
        "cat_method_comparison.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Saved:",
        save_path
    )


if __name__ == "__main__":

    main()