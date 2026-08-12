import torch

from models.modify_vit import get_vit_with_attention
from utils.preprocess import load_image

from explainers.grad_cam import ViTGradCAM

from visualization.attention_overlay import save_attention_overlay


image_path = "./sample_images/cat.jpg"


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else
    "cpu"
)


# Load model
model = get_vit_with_attention()

model.to(device)

model.eval()


# Load image
image = load_image(
    image_path
)

image = image.to(device)


# Forward prediction
with torch.no_grad():

    output = model(image)

    prediction = torch.argmax(
        output,
        dim=1
    ).item()


print(
    "Prediction:",
    prediction
)


# Target layer
target_layer = model.blocks[-1]


# Create Grad-CAM
gradcam = ViTGradCAM(
    model,
    target_layer
)


# Generate CAM
cam = gradcam.generate(
    image,
    target_class=prediction
)


print(
    "Grad-CAM shape:",
    cam.shape
)


# Save visualization
save_attention_overlay(
    image_path,
    cam,
    "./results/cat_gradcam.png"
)


print(
    "Saved Grad-CAM"
)