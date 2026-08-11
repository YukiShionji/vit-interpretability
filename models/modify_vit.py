import timm

from models.vit_attention import AttentionWithMap


def replace_attention(model):

    """
    Replace timm ViT attention modules
    with AttentionWithMap
    """

    for block in model.blocks:

        block.attn = AttentionWithMap(
            block.attn
        )

    return model



def get_vit_with_attention():

    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=True
    )

    model = replace_attention(model)

    model.eval()

    return model



if __name__ == "__main__":

    model = get_vit_with_attention()

    print(model.blocks[0].attn)