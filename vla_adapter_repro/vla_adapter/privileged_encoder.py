import torch
import torch.nn as nn


class FutureStateEncoder(nn.Module):
    """Encode future N-step states into tokens compatible with policy_dim.

    Expects input shape (B, N, state_dim) and returns (B, N, policy_dim).
    """

    def __init__(self, state_dim=6, n_steps=5, policy_dim=512, hidden_dim=256, use_pos_emb=True):
        super().__init__()
        self.state_dim = state_dim
        self.n_steps = n_steps
        self.policy_dim = policy_dim
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, policy_dim),
        )
        self.use_pos_emb = use_pos_emb
        if use_pos_emb:
            self.pos_emb = nn.Parameter(torch.randn(1, n_steps, policy_dim))
        else:
            self.register_buffer('pos_emb', torch.zeros(1, n_steps, policy_dim))

    def forward(self, future_states):
        # future_states: (B, N, state_dim)
        B, N, D = future_states.shape
        if N != self.n_steps:
            # allow different N at runtime by resizing pos_emb if necessary
            if self.use_pos_emb:
                pe = self.pos_emb
                if pe.size(1) != N:
                    pe = torch.nn.functional.interpolate(self.pos_emb.permute(0,2,1), size=N, mode='linear', align_corners=False).permute(0,2,1)
                pos = pe
            else:
                pos = self.pos_emb
        else:
            pos = self.pos_emb

        x = future_states.view(-1, D)
        x = self.mlp(x)
        x = x.view(B, N, self.policy_dim)
        if pos is not None:
            x = x + pos.to(x.dtype)
        return x
