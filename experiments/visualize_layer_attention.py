import torch

from models.modify_vit import get_vit_with_attention
from utils.preprocess import load_image

from explainers.attention_map import get_cls_attention
from visualization.attention_overlay import save_attention_overlay


image_path = "./sample_images/cat.jpg"


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else
    "cpu"
)


model = get_vit_with_attention()

model.to(device)

model.eval()


image = load_image(
    image_path
)

image = image.to(device)


with torch.no_grad():

    output = model(image)


print(
    "Prediction:",
    torch.argmax(output, dim=1).item()
)



layers = [
    0,
    5,
    11
]


for layer in layers:


    attention = (
        model
        .blocks[layer]
        .attn
        .attn_map
    )


    attention_map = get_cls_attention(
        attention
    )


    save_path = (
        f"./results/"
        f"cat_layer{layer}_attention.png"
    )


    save_attention_overlay(
        image_path,
        attention_map,
        save_path
    )


    print(
        f"Saved layer {layer}"
    )