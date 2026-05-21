import torch
import torch.nn as nn
import torchvision.models as models
from .l1 import L1Policy
from .privileged_encoder import FutureStateEncoder


class SimpleImageEncoder(nn.Module):
    def __init__(self, out_dim=512, pretrained=True):
        super().__init__()
        resnet = models.resnet18(pretrained=pretrained)
        modules = list(resnet.children())[:-1]
        self.backbone = nn.Sequential(*modules)
        self.fc = nn.Linear(resnet.fc.in_features, out_dim)

    def forward(self, x):
        # x: B,3,224,224
        f = self.backbone(x).flatten(1)
        return self.fc(f)


class SimpleTextEncoder(nn.Module):
    def __init__(self, vocab_size=1000, emb_dim=128, hidden_dim=512):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(emb_dim, hidden_dim)

    def forward(self, tokens):
        # tokens: B, L (long)
        # If tokens come from a large tokenizer (e.g. Qwen), map them into the embedding range.
        # This keeps this lightweight encoder usable as a baseline/critic input without allocating a huge vocab.
        tokens = tokens % self.emb.num_embeddings
        e = self.emb(tokens)  # B,L,emb
        e = e.mean(dim=1)
        return self.proj(e)


class VLAAdapter(nn.Module):
    """Simplified VLA-Adapter: image + instruction -> 7-d action vector using L1Policy"""

    def __init__(self, img_dim=512, txt_dim=512, policy_dim=512, action_dim=7, seq_len=4, injection_scale=1.0):
        super().__init__()
        self.img_enc = SimpleImageEncoder(out_dim=img_dim)
        self.txt_enc = SimpleTextEncoder(emb_dim=128, hidden_dim=txt_dim)

        # project encoders to policy_dim if needed
        if img_dim != policy_dim:
            self.img_proj = nn.Linear(img_dim, policy_dim)
        else:
            self.img_proj = None

        if txt_dim != policy_dim:
            self.txt_proj = nn.Linear(txt_dim, policy_dim)
        else:
            self.txt_proj = None

        self.injection_scale = injection_scale
        self.policy = L1Policy(dim=policy_dim, n_heads=8, seq_len=seq_len, action_dim=action_dim)

        if injection_scale == 'tanh(g)':
            self.g = nn.Parameter(torch.zeros(1))
        else:
            self.g = None

    def forward(self, image, tokens, init_actions=None):
        i = self.img_enc(image)
        t = self.txt_enc(tokens)
        if self.img_proj is not None:
            i = self.img_proj(i)
        if self.txt_proj is not None:
            t = self.txt_proj(t)

        if self.injection_scale == 'tanh(g)':
            scale = torch.tanh(self.g)
            i = i * scale
            t = t * scale
        elif self.injection_scale != 1.0:
            i = i * self.injection_scale
            t = t * self.injection_scale

        # build context tokens: [img, txt]
        context = torch.stack([i, t], dim=1)
        return self.policy(context, init_actions=init_actions)


class PrivilegedVLAAdapter(VLAAdapter):
    """VLAAdapter variant that accepts future N-step privileged states from the evader.

    forward(image, tokens, future_states=None, init_actions=None)
    - future_states: (B, N, state_dim) or None
    """

    def __init__(self, img_dim=512, txt_dim=512, policy_dim=512, action_dim=7,
                 seq_len=4, injection_scale=1.0,
                 future_state_dim=6, future_steps=5, future_hidden=256,
                 future_use_pos=True):
        super().__init__(img_dim=img_dim, txt_dim=txt_dim, policy_dim=policy_dim,
                         action_dim=action_dim, seq_len=seq_len, injection_scale=injection_scale)
        # encoder for privileged future states
        self.future_encoder = FutureStateEncoder(state_dim=future_state_dim,
                                                 n_steps=future_steps,
                                                 policy_dim=policy_dim,
                                                 hidden_dim=future_hidden,
                                                 use_pos_emb=future_use_pos)

    def forward(self, image, tokens, future_states=None, init_actions=None):
        """If future_states provided, include their token embeddings into context.

        Returns policy output identical to base class.
        """
        i = self.img_enc(image)
        t = self.txt_enc(tokens)
        if self.img_proj is not None:
            i = self.img_proj(i)
        if self.txt_proj is not None:
            t = self.txt_proj(t)

        if self.injection_scale == 'tanh(g)':
            scale = torch.tanh(self.g)
            i = i * scale
            t = t * scale
        elif self.injection_scale != 1.0:
            i = i * self.injection_scale
            t = t * self.injection_scale

        context_list = [i.unsqueeze(1), t.unsqueeze(1)]

        if future_states is not None:
            # encode future states -> (B, N, policy_dim)
            future_tokens = self.future_encoder(future_states)
            context_list.append(future_tokens)

        # concatenate along token dimension
        context = torch.cat(context_list, dim=1)
        return self.policy(context, init_actions=init_actions)
