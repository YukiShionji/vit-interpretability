import numpy as np
import matplotlib.pyplot as plt

from PIL import Image


def save_attention_overlay(
        image_path,
        attention_map,
        save_path
):

    """
    Overlay attention map on original image
    """

    # load original image
    image = Image.open(
        image_path
    ).convert("RGB")


    image = image.resize(
        (224,224)
    )


    image = np.array(image)


    # attention map
    attention = attention_map.cpu().numpy()


    # resize 14x14 -> 224x224

    attention = Image.fromarray(
        attention
    )

    attention = attention.resize(
        (224,224),
        Image.Resampling.BICUBIC
    )


    attention = np.array(
        attention
    )


    plt.figure(
        figsize=(6,6)
    )


    plt.imshow(
        image
    )


    plt.imshow(
        attention,
        cmap="jet",
        alpha=0.45
    )


    plt.axis("off")


    plt.savefig(
        save_path,
        bbox_inches="tight",
        dpi=300
    )


    plt.close()