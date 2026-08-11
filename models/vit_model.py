import torch
import timm


def get_vit_model():
    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=True
    )

    model.eval()

    return model


def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )


if __name__ == "__main__":

    device = get_device()

    model = get_vit_model()
    model.to(device)

    print(model)
    print("Device:", device)