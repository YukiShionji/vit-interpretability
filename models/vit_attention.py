import torch
from torch import nn


class AttentionWithMap(nn.Module):

    def __init__(self, original_attn):

        super().__init__()

        self.qkv = original_attn.qkv
        self.proj = original_attn.proj

        self.num_heads = original_attn.num_heads
        self.scale = original_attn.scale

        self.attn_drop = original_attn.attn_drop
        self.proj_drop = original_attn.proj_drop

        self.q_norm = original_attn.q_norm
        self.k_norm = original_attn.k_norm

        self.attn_map = None


    def forward(
    self,
    x,
    attn_mask=None,
    is_causal=False,
    **kwargs
    ):

        B, N, C = x.shape

        qkv = (
            self.qkv(x)
            .reshape(
                B,
                N,
                3,
                self.num_heads,
                C // self.num_heads
            )
            .permute(
                2,0,3,1,4
            )
        )


        q, k, v = qkv.unbind(0)


        q = self.q_norm(q)
        k = self.k_norm(k)


        attn = (
            q @ k.transpose(-2,-1)
            * self.scale
        )


        if attn_mask is not None:
            attn = attn + attn_mask


        attn = attn.softmax(dim=-1)


        # 保存 attention matrix
        self.attn_map = attn.detach()


        attn = self.attn_drop(attn)


        x = attn @ v


        x = (
            x.transpose(1,2)
            .reshape(B,N,C)
        )


        x = self.proj(x)
        x = self.proj_drop(x)


        return x