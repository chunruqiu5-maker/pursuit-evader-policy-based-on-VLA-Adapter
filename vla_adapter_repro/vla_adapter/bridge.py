import torch
import torch.nn as nn


class BridgeAttention(nn.Module):
    """Cross-attention module: query attends to context (key/value)."""

    def __init__(self, dim, n_heads=8):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=n_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query, context):
        # query: (B, Q, D), context: (B, C, D)
        attn_out, _ = self.mha(query, context, context)
        return self.norm(query + attn_out)
