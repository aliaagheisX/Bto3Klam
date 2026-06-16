"""
model.py — Bidirectional LFM2.5 model construction.

What this file does
-------------------
1. Loads the base (causal) LFM2.5 model from HuggingFace to extract
   the remote-code classes (Lfm2Model, Lfm2ForCausalLM).
2. Builds `Lfm2BiModel`  — replaces every causal Conv1d with a symmetric
   (center-padded) Conv1d so the model can attend in both directions.
3. Builds `Lfm2BiForCausalLM` — wraps the causal LM head around the
   bidirectional backbone and adds the PEFT save/load interface.
4. Applies LoRA adapters on top of the backbone via `build_model()`.
"""

import logging
import types

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast

from config import TrainConfig

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# 1. Conv1d causal → bidirectional patch
# ──────────────────────────────────────────────────────────────────────────────

def _patch_conv_to_bidirectional(conv_module) -> None:
    """
    Replace the causal Conv1d in an LFM2 ShortConv layer with a symmetric
    (center-padded) Conv1d so information flows in both directions.
    
    Causal conv:      past ←──── current
    Bidirectional:    past ←──── current ────► future
    """
    kernel_size = conv_module.L_cache
    old = conv_module.conv

    new = nn.Conv1d(
        in_channels=old.in_channels,
        out_channels=old.out_channels,
        kernel_size=kernel_size,
        groups=old.groups,
        bias=old.bias is not None,
        padding=kernel_size // 2,  # symmetric centre-padding = bidirectional
    )
    new.weight.data.copy_(old.weight.data)
    if old.bias is not None:
        new.bias.data.copy_(old.bias.data)
    conv_module.conv = new

    # Override forward to always pass past_key_values=None
    # NOTE: drop cache_position — slow_forward does not accept it and
    #       we do not use KV-cache during training anyway.
    def _forward(self, hidden_states, past_key_values=None,
                 cache_position=None, attention_mask=None, **kw):
        return self.slow_forward(hidden_states, past_key_values=None,
                                 attention_mask=attention_mask)

    conv_module.forward = types.MethodType(_forward, conv_module)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Lfm2BiModel  (bidirectional backbone)
# ──────────────────────────────────────────────────────────────────────────────

def _build_bi_model_class(Lfm2Model):
    """
    Dynamically subclass the remote-code Lfm2Model to add:
      • `_make_bidirectional()` — patches conv layers and attention flags
      • `from_pretrained()`    — loads weights then calls _make_bidirectional
      • `forward()`            — builds a symmetric 4-D attention mask so
                                  attention layers see all tokens, not just past ones
    """

    class Lfm2BiModel(Lfm2Model):

        # ── Bidirectional conversion ──────────────────────────────────────────
        def _make_bidirectional(self) -> None:
            n_conv = 0
            for layer in self.layers:
                # Linear layers (conv-based SSM) → patch conv
                if not layer.is_attention_layer and hasattr(layer, "conv"):
                    _patch_conv_to_bidirectional(layer.conv)
                    n_conv += 1
                # Attention layers → disable causal mask flag
                elif layer.is_attention_layer and hasattr(layer, "attn"):
                    if hasattr(layer.attn, "is_causal"):
                        layer.attn.is_causal = False
            logger.info(f"Bidirectional conversion: patched {n_conv} conv layers.")

        # ── Load pretrained weights then convert ─────────────────────────────
        @classmethod
        def from_pretrained(cls, name_or_path, *args, **kwargs):
            config = kwargs.pop("config", None)
            if config is None:
                config = AutoConfig.from_pretrained(
                    name_or_path,
                    trust_remote_code=kwargs.get("trust_remote_code", True),
                )
            base = Lfm2Model.from_pretrained(name_or_path, *args, config=config, **kwargs)

            # Re-instantiate under our subclass and copy weights
            instance = cls.__new__(cls)
            Lfm2Model.__init__(instance, config)
            instance.load_state_dict(base.state_dict(), strict=True)
            del base

            instance._make_bidirectional()
            return instance

        # ── Forward pass with symmetric attention mask ────────────────────────
        def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                    inputs_embeds=None, output_hidden_states=False,
                    return_dict=True, **kwargs):

            # Drop decoder-only cache arguments
            for k in ("past_key_values", "use_cache", "cache_position"):
                kwargs.pop(k, None)

            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)

            B, T, _ = inputs_embeds.shape
            device = inputs_embeds.device
            cache_position = torch.arange(T, device=device)

            if position_ids is None:
                position_ids = cache_position.unsqueeze(0).expand(B, -1)

            # Build a SYMMETRIC 4-D mask for attention layers:
            #   0.0  = attend,  large negative = ignore (padding)
            if attention_mask is not None and attention_mask.dim() == 2:
                km = attention_mask[:, None, None, :].expand(B, 1, T, T)
                qm = attention_mask[:, :, None, None].expand(B, T, 1, T)
                combined = (km * qm.transpose(1, 2)).to(inputs_embeds.dtype)
                bi_mask  = (1.0 - combined) * torch.finfo(inputs_embeds.dtype).min
                lin_mask = attention_mask   # 2-D mask kept for conv/linear layers
            else:
                bi_mask  = attention_mask
                lin_mask = None

            hidden = inputs_embeds
            pos_emb = self.rotary_emb(hidden, position_ids=position_ids)
            all_hidden = (hidden,) if output_hidden_states else None

            for layer in self.layers[: self.config.num_hidden_layers]:
                # Attention layers get the bidirectional 4-D mask;
                # Conv/SSM layers get the simpler 2-D padding mask.
                mask = bi_mask if layer.is_attention_layer else lin_mask
                hidden = layer(hidden,
                               attention_mask=mask,
                               position_embeddings=pos_emb,
                               position_ids=position_ids,
                               past_key_values=None,
                               cache_position=cache_position)
                if output_hidden_states:
                    all_hidden = all_hidden + (hidden,)

            hidden = self.embedding_norm(hidden)
            # CRITICAL FIX: return BaseModelOutputWithPast (not BaseModelOutput)
            # so Lfm2ForCausalLM.forward can access outputs.past_key_values
            return BaseModelOutputWithPast(
                last_hidden_state=hidden,
                hidden_states=all_hidden,
                past_key_values=None,
            )

    return Lfm2BiModel


# ──────────────────────────────────────────────────────────────────────────────
# 3. Lfm2BiForCausalLM  (LM head + PEFT interface)
# ──────────────────────────────────────────────────────────────────────────────

def _build_causal_lm_class(Lfm2ForCausalLM, Lfm2BiModel):
    """
    Subclass the remote-code CausalLM head and swap the inner backbone
    for Lfm2BiModel on `from_pretrained`.
    Also adds `get/set_model_for_peft` and `save_peft_model` so the
    MNTP trainer can save only the LoRA adapter weights.
    """

    class Lfm2BiForCausalLM(Lfm2ForCausalLM):

        @classmethod
        def from_pretrained(cls, name_or_path, *args, **kwargs):
            model = super().from_pretrained(name_or_path, *args, **kwargs)
            # Swap backbone class in-place (no weight copy needed)
            model.model.__class__ = Lfm2BiModel
            model.model._make_bidirectional()
            return model

        # PEFT interface -------------------------------------------------------
        def get_model_for_peft(self):
            return self.model

        def set_model_for_peft(self, m):
            self.model = m

        def save_peft_model(self, path):
            self.model.save_pretrained(path)

    return Lfm2BiForCausalLM


# ──────────────────────────────────────────────────────────────────────────────
# 4. Public factory — call this from train.py
# ──────────────────────────────────────────────────────────────────────────────

def build_model(cfg: TrainConfig, torch_dtype: torch.dtype):
    """
    Full model construction pipeline:
      1. Load base model → extract remote-code classes
      2. Build bidirectional subclasses
      3. Load weights into bidirectional model
      4. Wrap backbone with LoRA adapters
      5. Return (model, Lfm2BiForCausalLM class)
    """
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16":  torch.float16,
        "float32":  torch.float32,
    }
    dtype = dtype_map.get(cfg.torch_dtype, torch.bfloat16)

    # Step 1: probe the remote-code model to extract its classes
    logger.info("Probing base model to extract remote-code architecture classes...")
    probe = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path,
        trust_remote_code=cfg.trust_remote_code,
        torch_dtype=dtype,
    )
    Lfm2ForCausalLM = probe.__class__
    Lfm2Model       = probe.model.__class__
    del probe
    torch.cuda.empty_cache()
    logger.info(f"  CausalLM class : {Lfm2ForCausalLM.__name__}")
    logger.info(f"  Backbone class : {Lfm2Model.__name__}")

    # Step 2: build bidirectional subclasses
    Lfm2BiModel       = _build_bi_model_class(Lfm2Model)
    Lfm2BiForCausalLM = _build_causal_lm_class(Lfm2ForCausalLM, Lfm2BiModel)

    # Keep module paths consistent so HF internals don't complain
    Lfm2BiModel.__module__       = Lfm2Model.__module__
    Lfm2BiForCausalLM.__module__ = Lfm2ForCausalLM.__module__

    # Step 3: load weights into bidirectional model
    logger.info("Loading bidirectional LFM2.5 weights...")
    model = Lfm2BiForCausalLM.from_pretrained(
        cfg.model_name_or_path,
        trust_remote_code=cfg.trust_remote_code,
        torch_dtype=dtype,
    )

    # Step 4: detect linear modules and wrap with LoRA
    lora_targets = sorted({
        name.split(".")[-1]
        for name, mod in model.model.named_modules()
        if isinstance(mod, nn.Linear)
    })
    logger.info(f"LoRA target modules: {lora_targets}")

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=2 * cfg.lora_r,
        target_modules=lora_targets,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type=None,
    )
    model.model = get_peft_model(model.model, lora_cfg)
    model.model.print_trainable_parameters()

    return model