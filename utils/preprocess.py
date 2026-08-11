from torchvision import transforms
from PIL import Image


def get_transform():

    return transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )
    ])


def load_image(path):

    image = Image.open(path).convert("RGB")

    transform = get_transform()

    image = transform(image)

    return image.unsqueeze(0)