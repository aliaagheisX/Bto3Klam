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

import os  
from itertools import chain

def load_and_tokenize(cfg: TrainConfig, tokenizer: AutoTokenizer):
    logger.info(f"Downloading dataset: {cfg.dataset_name} / {cfg.dataset_config_name}")
    raw = load_dataset(cfg.dataset_name, cfg.dataset_config_name)
    def load_and_tokenize(cfg: TrainConfig, tokenizer: AutoTokenizer):
    logger.info(f"Downloading dataset: {cfg.dataset_name} / {cfg.dataset_config_name}")
    raw = load_dataset(cfg.dataset_name, cfg.dataset_config_name)

    # 1. Randomly sample the Training data (with a safety check for size)
    if "train" in raw:
        train_cap = min(1000000, len(raw["train"])) # Prevents IndexError if dataset is small
        raw["train"] = raw["train"].shuffle(seed=42).select(range(train_cap))

    # 2. Handle Validation data
    if "validation" in raw:
        # If the dataset ALREADY has a validation split, shuffle and cap it randomly
        val_cap = min(15000, len(raw["validation"])) # Adjust 50k to whatever cap you want
        raw["validation"] = raw["validation"].shuffle(seed=42).select(range(val_cap))
        
    else:
        # If the dataset is MISSING a validation split, create one dynamically
        logger.info("Validation split not found. Automatically creating a 5% validation split from the train set.")
        
        # NOTE: .train_test_split() automatically shuffles and selects rows 
        # completely at random using the seed provided!
        split_dataset = raw["train"].train_test_split(test_size=0.05, seed=42)
        
        from datasets import DatasetDict
        raw = DatasetDict({
            "train": split_dataset["train"],
            "validation": split_dataset["test"] # This is now a random subset
        })

    block = cfg.max_seq_length
    num_workers = os.cpu_count()

    # Combined function: tokenizes AND chunks in one pass per batch
    def _tokenize_and_chunk(batch):
        # Step 1: Tokenize right here
        tokenized = tokenizer(batch["text"], return_special_tokens_mask=True)
        
        # Step 2: Chunk immediately
        flat = {k: list(chain.from_iterable(tokenized[k])) for k in tokenized}
        total = (len(flat["input_ids"]) // block) * block
        
        return {k: [v[i: i + block] for i in range(0, total, block)]
                for k, v in flat.items()}

    # One single map call does all the heavy lifting
    lm_dataset = raw.map(
        _tokenize_and_chunk,
        batched=True,
        batch_size=4000,
        num_proc=num_workers,
        remove_columns=raw["train"].column_names, # Drops raw metadata columns safely
        desc="Tokenizing and Chunking",
    )

    # Defensive logging
    train_len = len(lm_dataset['train'])
    val_len = len(lm_dataset['validation']) if 'validation' in lm_dataset else 0

    logger.info(f"Dataset ready | "
                f"train={train_len} samples | "
                f"validation={val_len} samples | "
                f"block_size={block}")
    return lm_dataset# Data Collator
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
