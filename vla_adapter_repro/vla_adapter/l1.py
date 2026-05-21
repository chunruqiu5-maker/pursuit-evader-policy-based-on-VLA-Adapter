import torch
import torch.nn as nn
from .bridge import BridgeAttention


class L1Policy(nn.Module):
    """Simplified L1 policy network: learnable action tokens + single cross-attention layer."""

    def __init__(self, dim=512, n_heads=8, seq_len=4, action_dim=7):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len
        self.action_tokens = nn.Parameter(torch.randn(1, seq_len, dim))
        self.bridge = BridgeAttention(dim, n_heads=n_heads)
        self.proj = nn.Linear(dim, action_dim)
        self.action_proj = nn.Linear(action_dim, dim)

    def forward(self, context, init_actions=None):
        # context: (B, C, D)
        B = context.size(0)
        if init_actions is None:
            x = self.action_tokens.expand(B, -1, -1)
        else:
            z = self.action_proj(init_actions)
            x = z.unsqueeze(1).expand(-1, self.seq_len, -1)

        x = self.bridge(x, context)
        out = x.mean(dim=1)
        return self.proj(out)
