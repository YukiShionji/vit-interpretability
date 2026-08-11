import torch


from models.modify_vit import get_vit_with_attention
from utils.preprocess import load_image

from explainers.attention_rollout import attention_rollout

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
    torch.argmax(
        output,
        dim=1
    ).item()
)



# collect all layers

attentions = []


for block in model.blocks:

    attentions.append(
        block.attn.attn_map
    )



print(
    "Layers:",
    len(attentions)
)



rollout_map = attention_rollout(
    attentions
)



print(
    "Rollout shape:",
    rollout_map.shape
)



save_attention_overlay(
    image_path,
    rollout_map,
    "./results/cat_attention_rollout.png"
)


print(
    "Saved rollout"
)