import torch

from models.vit_model import get_vit_model, get_device
from utils.preprocess import load_image


image_path = "./sample_images/cat.jpg"


device = get_device()


model = get_vit_model()
model.to(device)


image = load_image(image_path)
image = image.to(device)


with torch.no_grad():

    output = model(image)

    prediction = torch.argmax(output, dim=1)


print("Output shape:", output.shape)
print("Prediction index:", prediction.item())