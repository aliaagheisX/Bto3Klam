"""
modeling_lfm2_bi.py
-------------------
Bidirectional LFM2 model for encoder tasks (MNTP, NER, RE).

Two components:
  - Lfm2BiModel:         backbone with bidirectional attention + symmetric convolutions
  - Lfm2BiForMaskedLM:    MNTP training wrapper with standard MLM LM head prediction

Bug fixes over original submission:
  1. CUDA fast path (causal_conv1d_fn) bypassed via forward() override
  2. from_pretrained loads causal LM weights cleanly (no double conversion)
  3. ForMaskedLM wrapper added for MNTP training
  4. Proper 4D attention mask construction for GQA layers
"""

import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.modeling_outputs import BaseModelOutput, MaskedLMOutput
from transformers.models.lfm2.modeling_lfm2 import (
    Lfm2ForCausalLM,
    Lfm2Model,
    Lfm2PreTrainedModel,
    Lfm2ShortConv,
)


# ---------------------------------------------------------------------------
# Core conversion: causal conv → bidirectional conv
# ---------------------------------------------------------------------------

def _make_conv_bidirectional(conv_module: Lfm2ShortConv) -> None:
    """
    Convert a single Lfm2ShortConv layer to bidirectional in-place.

    How the original causal conv works (confirmed from source):
        self.conv = nn.Conv1d(..., padding=L_cache-1)   # left-only padding
        conv_out  = self.conv(Bx)[..., :seqlen]         # trim excess right tokens

    For kernel_size=4 (LFM2-350M), original padding=3:
        output_len = T + 2*3 - 4 + 1 = T + 3  →  [:T] = T  ✓  (causal left-only)

    Bidirectional fix — replace with symmetric padding=kernel_size//2=2:
        output_len = T + 2*2 - 4 + 1 = T + 1  →  [:T] = T  ✓  (center-padded)

    Critical: override forward() to always call slow_forward().
    Without this, CUDA path calls causal_conv1d_fn and ignores self.conv entirely.
    """
    kernel_size = conv_module.L_cache  # == config.conv_L_cache (4 for LFM2-350M)
    old_conv    = conv_module.conv

    # Replace conv with symmetric padding version, copy pretrained weights
    new_conv = nn.Conv1d(
    in_channels=old_conv.in_channels,
    out_channels=old_conv.out_channels,
    kernel_size=kernel_size,
    groups=old_conv.groups,
    bias=old_conv.bias is not None,
    padding=kernel_size // 2,
).to(device=old_conv.weight.device, dtype=old_conv.weight.dtype) # <-- CRITICAL SAFEGUARD
  
    new_conv.weight.data.copy_(old_conv.weight.data)
    if old_conv.bias is not None:
        new_conv.bias.data.copy_(old_conv.bias.data)

    conv_module.conv = new_conv

    # Override forward to bypass causal CUDA kernel (causal_conv1d_fn).
    # slow_forward calls self.conv which is now the symmetric version.
    def _bidirectional_forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values=None,
        cache_position=None,
        attention_mask=None,
        **kwargs,
    ) -> torch.Tensor:
        # Force slow_forward — never causal_conv1d_fn
        return self.slow_forward(
            hidden_states,
            past_key_values=None,       # no caching during encoding
            attention_mask=attention_mask,
        )

    conv_module.forward = types.MethodType(_bidirectional_forward, conv_module)


# ---------------------------------------------------------------------------
# Bidirectional backbone
# ---------------------------------------------------------------------------

class Lfm2BiModel(Lfm2Model):
    """
    LFM2 backbone converted to bidirectional operation.

    Changes vs Lfm2Model:
      - GQA layers: full 4D attention mask (no causal triangular mask)
      - Conv layers: symmetric padding + slow_forward forced (via _make_conv_bidirectional)

    State dict keys are identical to Lfm2Model for clean weight loading.
    """

    def __init__(self, config):
        super().__init__(config)
        # Do NOT call _make_bidirectional here — weights are random at init.
        # It is called in from_pretrained after weights are loaded.

    def _make_bidirectional(self) -> None:
        """Convert all conv layers in-place and disable causal masking in attention layers."""
        converted = 0
        for layer in self.layers:
            if not layer.is_attention_layer and hasattr(layer, "conv"):
                _make_conv_bidirectional(layer.conv)
                converted += 1
            elif layer.is_attention_layer and hasattr(layer, "self_attn"):
                if hasattr(layer.self_attn, "is_causal"):
                    layer.self_attn.is_causal = False
        print(f"[Lfm2BiModel] Converted {converted} conv layers to bidirectional and disabled causal attention masking.")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        """
        Load pretrained Lfm2Model weights then apply bidirectional conversion.

        Clean flow:
          1. Load into standard Lfm2Model (causal) to get pretrained weights
          2. Transfer weights to Lfm2BiModel instance
          3. Apply _make_bidirectional() exactly once
        """
        config = kwargs.pop("config", None)
        if config is None:
            config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path, **{
                    k: v for k, v in kwargs.items()
                    if k in ("trust_remote_code", "revision", "cache_dir")
                }
            )

        # Load causal model with pretrained weights
        base = Lfm2Model.from_pretrained(
            pretrained_model_name_or_path, *model_args, config=config, **kwargs
        )

        # Build bidirectional instance and transfer weights
        # Use __new__ + parent __init__ to avoid calling _make_bidirectional prematurely
        instance = cls.__new__(cls)
        Lfm2Model.__init__(instance, config)
        instance.load_state_dict(base.state_dict(), strict=True)

        del base  # free causal model memory

        # Apply bidirectional conversion once with pretrained weights in place
        instance._make_bidirectional()

        return instance

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.LongTensor = None,
        inputs_embeds: torch.Tensor = None,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs,
    ) -> BaseModelOutput:
        # Drop generation-only kwargs
        kwargs.pop("past_key_values", None)
        kwargs.pop("use_cache", None)
        kwargs.pop("cache_position", None)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        batch_size, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device

        # Position ids: full sequence, no offset
        cache_position = torch.arange(seq_len, device=device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        # --- Attention mask for GQA layers (4D additive) ---
        # Shape: (B, 1, T, T)  —  0 = attend, -inf = ignore
        if attention_mask is not None and attention_mask.dim() == 2:
            # (B, T) binary mask → (B, 1, T, T) additive mask
            # Key mask: which keys to ignore
            key_mask = attention_mask[:, None, None, :].expand(
                batch_size, 1, seq_len, seq_len
            )  # 1 = keep, 0 = pad
            # Query mask: ignore rows where query is padding
            query_mask = attention_mask[:, :, None, None].expand(
                batch_size, seq_len, 1, seq_len  # will broadcast
            )
            # Combined: only attend where both query and key are real tokens
            combined = (key_mask * query_mask.transpose(1, 2)).to(inputs_embeds.dtype)
            # Convert to additive: 0 → 0.0 (attend), 1 → min_val (ignore)... wait
            # 1 means real token (attend), 0 means pad (ignore)
            # Additive: real=0.0, pad=very_negative
            bi_attn_mask = (1.0 - combined) * torch.finfo(inputs_embeds.dtype).min

            # Linear mask for conv layers: 2D binary (B, T)
            linear_mask = attention_mask
        elif attention_mask is not None:
            # Already in 4D or other format, use as-is
            bi_attn_mask = attention_mask
            linear_mask = None
        else:
            bi_attn_mask = None
            linear_mask = None

        # --- Forward through layers ---
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        all_hidden_states = (hidden_states,) if output_hidden_states else None

        for layer in self.layers[:self.config.num_hidden_layers]:
            # GQA layers get 4D mask, conv layers get 2D binary mask
            layer_mask = bi_attn_mask if layer.is_attention_layer else linear_mask

            hidden_states = layer(
                hidden_states,
                attention_mask=layer_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=None,
                cache_position=cache_position,
            )

            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

        hidden_states = self.embedding_norm(hidden_states)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
        )


# ---------------------------------------------------------------------------
# MNTP training wrapper
# ---------------------------------------------------------------------------

class Lfm2BiForMaskedLM(Lfm2PreTrainedModel):
    """
    Lfm2BiModel wrapped with an LM head for MNTP (Masked Next Token Prediction).

    LLM2Vec MNTP insight: a decoder LM trains position i to predict token[i+1],
    so hidden[i] "points toward" the next token. After bidirectional conversion,
    hidden[k-1] has full left+right context and is the natural place to predict
    the masked token[k] — preserving the pretrained LM head's learned mapping.

    forward() shift:
        logits[:, k, :] = lm_head(hidden[:, k-1, :])

    This is consistent with the DataCollatorForLanguageModeling labels:
        labels[k] = original_token[k]  (at masked positions)
    so the loss is: CE(lm_head(hidden[k-1]), original_token[k]).

    Using hidden[k] directly (standard MLM) would feed the LM head a <mask>
    token embedding it was never pretrained on, causing a distribution mismatch.
    """

    def __init__(self, config):
        super().__init__(config)
        self.model   = Lfm2BiModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        """
        Load from a causal LFM2 checkpoint.
        Transfers both backbone weights and lm_head weights.
        """
        config = kwargs.pop("config", None)
        if config is None:
            config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path, **{
                    k: v for k, v in kwargs.items()
                    if k in ("trust_remote_code", "revision", "cache_dir")
                }
            )

        # Load full causal LM (backbone + lm_head)
        causal_lm = Lfm2ForCausalLM.from_pretrained(
            pretrained_model_name_or_path, *model_args, config=config, **kwargs
        )

        instance = cls(config)

        # Transfer backbone — uses Lfm2BiModel.from_pretrained logic via state_dict
        # We load into the already-created instance.model instead
        instance.model.load_state_dict(causal_lm.model.state_dict(), strict=True)
        instance.model._make_bidirectional()

        # Transfer LM head (pretrained — don't initialize randomly)
        instance.lm_head.weight.data.copy_(causal_lm.lm_head.weight.data)

        del causal_lm
        return instance

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

  # ── ADD THESE TWO METHODS HERE ──────────────────────────────────────────
    def get_output_embeddings(self):
        """Allows HF resize_token_embeddings to locate and expand the LM head."""
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        """Allows HF resize_token_embeddings to update the expanded LM head."""
        self.lm_head = new_embeddings
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        labels: torch.LongTensor = None,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs,
    ) -> MaskedLMOutput:
        """
        Args:
            input_ids:    (B, T) with mask tokens replacing ~20% of tokens
            attention_mask: (B, T) binary, 1=real token, 0=padding
            labels:       (B, T) original token ids at masked positions, -100 elsewhere
                          (produced by DataCollatorForLanguageModeling)

        Returns:
            MaskedLMOutput with loss, logits, hidden_states
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state  # (B, T, D)

        # LLM2Vec MNTP shift: predict token[k] from hidden[k-1].
        #
        # Rationale: the pretrained LM head maps hidden[i] → next_token[i+1].
        # After bidirectional conversion, hidden[k-1] has full left+right context
        # and is the natural representation to predict masked token[k].
        # Using hidden[k] directly would feed a <mask> embedding the LM head
        # was never trained on — causing a distribution mismatch.
        #
        # Prepend a zero vector for position 0 (no left context available),
        # drop the last hidden state (no token to predict after EOS).
        zero    = torch.zeros_like(hidden_states[:, :1, :])           # (B, 1, D)
        shifted = torch.cat([zero, hidden_states[:, :-1, :]], dim=1)  # (B, T, D)
        logits  = self.lm_head(shifted)                               # (B, T, vocab_size)

        loss = None
        if labels is not None:
            # Only compute loss on masked positions (labels != -100)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

        return MaskedLMOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
        )
