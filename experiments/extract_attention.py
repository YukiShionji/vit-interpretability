import torch

from models.modify_vit import get_vit_with_attention
from utils.preprocess import load_image


image_path = "./sample_images/cat.jpg"


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# load model
model = get_vit_with_attention()
model.to(device)


# load image
image = load_image(image_path)
image = image.to(device)


# forward
with torch.no_grad():

    output = model(image)


print(
    "Prediction:",
    torch.argmax(output).item()
)


# extract attention

for i, block in enumerate(model.blocks):

    attn = block.attn.attn_map

    print(
        f"Layer {i}:",
        attn.shape
    )