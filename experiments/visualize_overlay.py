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



attention = (
    model
    .blocks[-1]
    .attn
    .attn_map
)


attention_map = get_cls_attention(
    attention
)


save_attention_overlay(
    image_path,
    attention_map,
    "./results/cat_attention_overlay.png"
)


print(
    "Saved overlay"
)