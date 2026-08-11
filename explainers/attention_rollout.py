import torch


def attention_rollout(
        attentions,
        discard_ratio=0.0
):
    """
    Attention Rollout for Vision Transformer

    Args:
        attentions:
            list of attention matrices

            each:
            [B, heads, tokens, tokens]

        discard_ratio:
            remove low attention values

    Returns:
        rollout attention map
        [14,14]
    """


    result = None


    for attention in attentions:


        # remove batch dimension
        attention = attention[0]


        # average heads
        attention = attention.mean(
            dim=0
        )


        # optional discard
        if discard_ratio > 0:

            flat = attention.flatten()

            threshold = torch.quantile(
                flat,
                discard_ratio
            )

            attention = torch.where(
                attention >= threshold,
                attention,
                torch.zeros_like(attention)
            )


        # add residual connection
        eye = torch.eye(
            attention.size(-1)
        ).to(
            attention.device
        )


        attention = attention + eye


        # normalize
        attention = (
            attention /
            attention.sum(
                dim=-1,
                keepdim=True
            )
        )


        if result is None:

            result = attention

        else:

            result = torch.matmul(
                attention,
                result
            )


    # CLS token -> patch tokens

    mask = result[0,1:]


    # 196 patches -> 14×14

    mask = mask.reshape(
        14,
        14
    )


    # normalize

    mask = (
        mask-mask.min()
    ) / (
        mask.max()-mask.min()
    )


    return mask