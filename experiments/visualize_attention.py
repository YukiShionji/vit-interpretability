import torch
import matplotlib.pyplot as plt
import numpy as np

from models.modify_vit import get_vit_with_attention
from utils.preprocess import load_image
from explainers.attention_map import get_cls_attention


image_path = "./sample_images/cat.jpg"


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# -----------------------
# Load model
# -----------------------

model = get_vit_with_attention()

model.to(device)

model.eval()


# -----------------------
# Load image
# -----------------------

image = load_image(image_path)

image = image.to(device)


# -----------------------
# Forward
# -----------------------

with torch.no_grad():

    output = model(image)


prediction = torch.argmax(
    output,
    dim=1
)


print(
    "Prediction:",
    prediction.item()
)


# -----------------------
# Get last layer attention
# -----------------------

attention = (
    model
    .blocks[-1]
    .attn
    .attn_map
)


print(
    "Attention shape:",
    attention.shape
)


# -----------------------
# Convert to attention map
# -----------------------

attention_map = get_cls_attention(
    attention
)


print(
    "Map shape:",
    attention_map.shape
)


# -----------------------
# Save heatmap
# -----------------------

plt.figure(figsize=(5,5))

plt.imshow(
    attention_map.cpu(),
    cmap="jet"
)

plt.axis("off")


plt.savefig(
    "./results/cat_attention.png",
    bbox_inches="tight",
    dpi=300
)


plt.close()


print(
    "Saved: results/cat_attention.png"
)