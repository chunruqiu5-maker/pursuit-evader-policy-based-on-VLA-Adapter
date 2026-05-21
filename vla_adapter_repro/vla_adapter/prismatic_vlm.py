import os
import sys
import torch
import torch.nn as nn
from .model import SimpleImageEncoder, SimpleTextEncoder


class PrismaticVLMs(nn.Module):
    """
    Placeholder implementation of PrismaticVLMs.

    Intended real integrations (placeholders here):
    - visual embed: DINOv2 + SigLIP -> visual tokens
    - text backbone: Qwen2.5-0.5B for instruction encoding
    - action-query processing -> produces action-query hidden tokens

    This file provides a lightweight stand-in that produces
    `C_t_R` and `C_t_AQ` with correct shapes and projection layers.
    Replace internals with actual DINOv2/SigLIP/Qwen code when available.
    """

    def __init__(self, policy_dim=512, img_dim=512, txt_dim=512, aq_dim=256):
        super().__init__()
        # lightweight visual/text encoders used as placeholders
        self.visual_encoder = SimpleImageEncoder(out_dim=img_dim, pretrained=False)
        self.text_encoder = SimpleTextEncoder(emb_dim=128, hidden_dim=txt_dim)

        # projectors to policy_dim
        self.vis_proj = nn.Linear(img_dim, policy_dim)
        self.txt_proj = nn.Linear(txt_dim, policy_dim)

        # action-query projector (maps AQ tokens to policy_dim tokens)
        self.aq_mlp = nn.Sequential(
            nn.Linear(aq_dim, policy_dim),
            nn.ReLU(),
            nn.Linear(policy_dim, policy_dim)
        )

        # when integrating Qwen, use its hidden states as token sequences
        # for now we will emit single-token representations for C_t^R and C_t^AQ

    def forward(self, image, instruction_tokens, action_query=None):
        """
        Args:
            image: tensor (B,3,H,W)
            instruction_tokens: tensor (B,L)
            action_query: optional tensor (B, aq_dim) or None

        Returns:
            C_R: (B, 1, policy_dim)  -- raw hidden token(s) from visual+text
            C_AQ: (B, 1, policy_dim) -- action-query hidden token(s)
        """
        B = image.shape[0]
        v = self.visual_encoder(image)  # (B, img_dim)
        t = self.text_encoder(instruction_tokens)  # (B, txt_dim)

        v_p = self.vis_proj(v)
        t_p = self.txt_proj(t)

        # combine visual+text into a single raw hidden token
        c_r = v_p + t_p
        c_r = c_r.unsqueeze(1)  # (B,1,policy_dim)

        if action_query is None:
            # default zero AQ
            aq = torch.zeros((B, self.aq_mlp[0].in_features), device=image.device)
        else:
            aq = action_query

        c_aq = self.aq_mlp(aq)
        c_aq = c_aq.unsqueeze(1)

        return c_r, c_aq


class RealPrismaticVLM(PrismaticVLMs):
    """

    Semi-real VLM integration.





    Visual: uses SimpleImageEncoder (ResNet18, lightweight, 512-dim output)
    Text: loads Qwen2.5-0.5B via transformers for real instruction encoding
    Action-query: processed via MLP










    This avoids loading the full Prismatic/OpenVLA checkpoint (which bundles
    DINOv2+SigLIP+Qwen+action head) to save GPU memory and avoid shape mismatches.
    """

    def __init__(self, policy_dim=512, img_dim=512, txt_dim=512, aq_dim=256, device="cpu", qwen_model_name=None, qwen_layer=None):
        super().__init__(policy_dim=policy_dim, img_dim=img_dim, txt_dim=txt_dim, aq_dim=aq_dim)
        self.device = device
        self.qwen_model_name = qwen_model_name

        self.qwen_layer = qwen_layer if qwen_layer is not None else -1




        # Keep placeholders as defaults; we only try to upgrade the text encoder.
        self.real_tokenizer = None

        self.real_text = None
        self.real_ok = False



















        # ---- Load Qwen2.5-0.5B text model only (~1-2GB in fp16) ----
        if self.qwen_model_name is not None:
            try:







                from transformers import AutoModel, AutoTokenizer






















                if isinstance(self.device, torch.device):
                    dev_type = self.device.type
                else:
                    dev_type = str(self.device)







                torch_dtype = torch.bfloat16 if (dev_type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16





                self.real_tokenizer = AutoTokenizer.from_pretrained(
                    self.qwen_model_name, use_fast=True, trust_remote_code=False
                )
                if getattr(self.real_tokenizer, "pad_token_id", None) is None and getattr(self.real_tokenizer, "eos_token_id", None) is not None:
                    self.real_tokenizer.pad_token = self.real_tokenizer.eos_token









                self.real_text = AutoModel.from_pretrained(
                    self.qwen_model_name,
                    output_hidden_states=True,
                    trust_remote_code=False,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                ).to(self.device)
                self.real_text.eval()
























                self.real_ok = True
                print(f"[RealPrismaticVLM] Loaded Qwen text model from {self.qwen_model_name}")

            except Exception as e:
                warnings.warn(f"[RealPrismaticVLM] Failed to load Qwen text model: {e}. Falling back to SimpleTextEncoder.")
                self.real_tokenizer = None
                self.real_text = None
                self.real_ok = False









    def forward(self, image, instruction_tokens, action_query=None):


        # Use real Qwen text encoder if available
        if self.real_ok and self.real_text is not None and self.real_tokenizer is not None:
            try:
                # Visual: use SimpleImageEncoder (always compatible)
                with torch.no_grad():



                    v = self.visual_encoder(image)  # (B, img_dim)
                    # Image without gradient
                    v_vec = v




                # Text: use Qwen2.5
                with torch.no_grad():
                    if isinstance(instruction_tokens, torch.Tensor) and instruction_tokens.dtype == torch.long:
                        inputs = {'input_ids': instruction_tokens.to(self.device)}
                    else:
                        texts = [t if isinstance(t, str) else str(t) for t in instruction_tokens]
                        inputs = self.real_tokenizer(texts, return_tensors='pt', padding=True).to(self.device)


                    out = self.real_text(**inputs, output_hidden_states=True, return_dict=True)
                    hidden_states = getattr(out, 'hidden_states', None)
                    if hidden_states is not None and len(hidden_states) > 0:
                        layer_idx = self.qwen_layer
                        if layer_idx < 0:
                            layer_idx = len(hidden_states) + layer_idx
                        layer_idx = max(0, min(layer_idx, len(hidden_states)-1))
                        t_vec = hidden_states[layer_idx].mean(dim=1)
                    else:
                        t_vec = out.last_hidden_state.mean(dim=1)







                # Project to policy_dim
                v_p = self.vis_proj(v_vec)
                t_p = self.txt_proj(t_vec)









                c_r = (v_p + t_p).unsqueeze(1)  # (B,1,policy_dim)






















                if action_query is None:
                    aq = torch.zeros((image.shape[0], self.aq_mlp[0].in_features), device=image.device)
                else:
                    aq = action_query

                c_aq = self.aq_mlp(aq).unsqueeze(1)
                return c_r, c_aq


            except Exception as e:
                warnings.warn(f"[RealPrismaticVLM] Forward with Qwen failed ({e}), falling back to placeholder.")
                return super().forward(image, instruction_tokens, action_query)


        # Fallback: use lightweight text encoder
        return super().forward(image, instruction_tokens, action_query)
