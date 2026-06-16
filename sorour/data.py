"""
data.py — Dataset loading and preprocessing for MNTP training.

What this file does
-------------------
1. `setup_tokenizer()`  — loads the tokenizer and adds a mask token if missing.
2. `load_and_tokenize()` — downloads the dataset, tokenizes all text, and
                           chunks it into fixed-length blocks ready for training.
3. `build_data_collator()` — returns the right MLM collator based on config:
     • "all_mask"  → AllMaskDataCollator  (100% of selected tokens → [MASK])
     • "default"   → standard HuggingFace DataCollatorForLanguageModeling
                      (80% mask / 10% random / 10% original)
"""

import logging

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
from itertools import chain

from config import TrainConfig

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Tokenizer
# ──────────────────────────────────────────────────────────────────────────────

def setup_tokenizer(cfg: TrainConfig) -> AutoTokenizer:
    """Load tokenizer and ensure it has pad and mask tokens."""
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name_or_path,
        trust_remote_code=cfg.trust_remote_code,
    )

    # LFM2.5 has no pad token by default → reuse eos
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # MNTP requires a mask token
    if tokenizer.mask_token is None:
        if cfg.mask_token_type == "blank":
            tokenizer.mask_token = "_"
        elif cfg.mask_token_type == "eos":
            tokenizer.mask_token = tokenizer.eos_token
        elif cfg.mask_token_type == "mask":
            tokenizer.add_tokens(["<<mask>"])
            tokenizer.mask_token = "<mask>"
        else:
            raise ValueError(f"Unknown mask_token_type: {cfg.mask_token_type!r}")

    logger.info(f"Tokenizer ready | vocab={len(tokenizer)} | "
                f"mask_token={tokenizer.mask_token!r} | "
                f"pad_token={tokenizer.pad_token!r}")
    return tokenizer


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

def load_and_tokenize(cfg: TrainConfig, tokenizer: AutoTokenizer):
    """
    Pipeline:
      raw text  →  tokenize  →  concatenate  →  split into fixed-length blocks

    Returns a DatasetDict with 'train' and 'validation' splits,
    where every example is exactly cfg.max_seq_length tokens long.
    """
    logger.info(f"Downloading dataset: {cfg.dataset_name} / {cfg.dataset_config_name}")
    raw = load_dataset(cfg.dataset_name, cfg.dataset_config_name)

    # Step 1: tokenize — keep special_tokens_mask so the collator
    # knows which positions it must not mask
    def _tokenize(batch):
        return tokenizer(batch["text"], return_special_tokens_mask=True)

    tokenized = raw.map(
        _tokenize,
        batched=True,
        remove_columns=["text"],
        desc="Tokenising",
    )

    # Step 2: concatenate all token ids into one long stream,
    # then cut it into non-overlapping blocks of max_seq_length
    block = cfg.max_seq_length

    
    def _chunk_into_blocks(batch):
        # ✅ Optimized: Linear O(N) flattening via itertools
        flat = {k: list(chain.from_iterable(batch[k])) for k in batch}
        
        total = (len(flat["input_ids"]) // block) * block
        return {k: [v[i: i + block] for i in range(0, total, block)]
                for k, v in flat.items()}
                
    lm_dataset = tokenized.map(
        _chunk_into_blocks,
        batched=True,
        desc="Chunking into blocks",
    )

    logger.info(f"Dataset ready | "
                f"train={len(lm_dataset['train'])} samples | "
                f"validation={len(lm_dataset['validation'])} samples | "
                f"block_size={block}")
    return lm_dataset


# ──────────────────────────────────────────────────────────────────────────────
# Data Collator
# ──────────────────────────────────────────────────────────────────────────────

class AllMaskDataCollator(DataCollatorForLanguageModeling):
    """
    Variant of MLM collator that replaces 100% of selected tokens with [MASK].

    Standard MLM  →  80% [MASK]  /  10% random  /  10% unchanged
    AllMask       →  100% [MASK]

    MNTP uses AllMask because the model must predict the NEXT token,
    not reconstruct the current one, so there is no need for the
    random/unchanged fractions that help standard BERT.
    """

    def torch_mask_tokens(self, inputs, special_tokens_mask=None, **kwargs):
        """
        Mask 100% of selected tokens (no random/unchanged fraction).

        **kwargs absorbs extra arguments (e.g. offset_mapping) that newer
        transformers versions pass to torch_mask_tokens but which we do
        not need for MNTP.
        """
        labels = inputs.clone()

        # Draw the masking probability matrix
        prob = torch.full(labels.shape, self.mlm_probability)

        if special_tokens_mask is None:
            special_tokens_mask = [
                self.tokenizer.get_special_tokens_mask(v, already_has_special_tokens=True)
                for v in labels.tolist()
            ]
            special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
        else:
            # CRITICAL FIX: newer transformers pass this as int/long tensor
            # from the batch features. We must cast it to bool for masked_fill_.
            special_tokens_mask = torch.as_tensor(
                special_tokens_mask, dtype=torch.bool, device=inputs.device
            )

        # Never mask special tokens (BOS, EOS, PAD …)
        prob.masked_fill_(special_tokens_mask, 0.0)

        masked = torch.bernoulli(prob).bool()

        # Positions that are NOT masked → label = -100 (ignored in loss)
        labels[~masked] = -100

        # Replace ALL selected positions with [MASK]
        inputs[masked] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        return inputs, labels


def build_data_collator(cfg: TrainConfig, tokenizer: AutoTokenizer):
    """Return the appropriate data collator based on config."""
    if cfg.data_collator_type == "all_mask":
        collator = AllMaskDataCollator(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=cfg.mlm_probability,
        )
    else:
        collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=cfg.mlm_probability,
        )
    logger.info(f"Data collator: {collator.__class__.__name__} "
                f"(mlm_probability={cfg.mlm_probability})")
    return collator
