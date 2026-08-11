import torch


def get_cls_attention(attention):
    """
    Convert ViT attention matrix into spatial attention map.

    Args:
        attention:
            Tensor shape:
            [B, heads, tokens, tokens]

    Returns:
            Tensor shape:
            [14,14]
    """

    # remove batch dimension
    attention = attention[0]


    # average attention heads
    attention = attention.mean(dim=0)


    # CLS token attends to image patches
    cls_attention = attention[0, 1:]


    # 196 patches -> 14 x 14
    attention_map = cls_attention.reshape(
        14,
        14
    )


    attention_map = (
        attention_map -
        attention_map.min()
    ) / (
        attention_map.max()
        -
        attention_map.min()
    )


    return attention_map
    