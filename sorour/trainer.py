"""
trainer.py — Optimizer, scheduler, and training loop for MNTP.

Optimizer modes (set via config: optimizer_type)
-------------------------------------------------
  "adamw"      : Standard AdamW with weight-decay param groups.
                 Safe, well-tested, use as baseline.

  "muon_adamw" : Hybrid Muon + AdamW (torch.optim.Muon, PyTorch >= 2.9).
                 Muon  → 2D+ matrix LoRA params  (attention, MLP, conv weights)
                 AdamW → everything else          (norms, biases, embeddings)

                 Uses adjust_lr_fn="match_rms_adamw" so Muon reuses the same
                 lr as AdamW — one LR, one scheduler, no scale mismatch.

Why two groups for Muon?
  Muon orthogonalizes the momentum of MATRIX params via Newton-Schulz.
  It is undefined for 1D tensors (biases, norms) — those must stay on AdamW.

Scheduler
---------
  WSD (Warmup → Stable → cosine Decay).
  Both optimizer modes use a single scheduler instance since
  match_rms_adamw normalizes Muon LR to the same scale as AdamW.

Training loop
-------------
  HuggingFace Trainer handles:
    • gradient accumulation, mixed precision (bf16), checkpointing
    • logging (loss, lr, grad_norm), evaluation
  We inject our optimizer + scheduler explicitly via optimizers= argument.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import torch
from torch.optim import AdamW
from transformers import (
    Trainer,
    TrainerCallback,
    TrainingArguments,
    get_scheduler,
    set_seed,
)

# In trainer.py
from config import TrainConfig  # ◄── Single source of truth
from transformers.trainer_utils import get_last_checkpoint
# ✅ Add clean data.py imports
from data import setup_tokenizer, load_and_tokenize, build_data_collator
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parameter partitioning
# ---------------------------------------------------------------------------

# These name patterns should NEVER go to Muon (must stay on AdamW)
_ADAMW_ONLY_PATTERNS = {
    "embed",           # token embedding table
    "norm",            # all layer norms
    "bias",            # all bias vectors
    "lm_head",         # output projection tied to embeddings
}

# These patterns also skip weight decay (but can go to Muon if matrix-shaped)
_NO_DECAY_PATTERNS = {
    "bias",
    "layer_norm.weight",
    "layernorm.weight",
    "norm.weight",
    "embedding_norm.weight",
}


def _is_adamw_only(name: str, param: torch.Tensor) -> bool:
    """Return True if this parameter must be handled by AdamW, not Muon."""
    # Must be adamw-only if: 1D tensor OR name matches adamw-only patterns
    if param.ndim < 2:
        return True
    return any(pat in name.lower() for pat in _ADAMW_ONLY_PATTERNS)


def _has_weight_decay(name: str) -> bool:
    """Return True if this parameter should receive weight decay."""
    return not any(pat in name.lower() for pat in _NO_DECAY_PATTERNS)


def _partition_params(model) -> Tuple[List, List, List, List]:
    """
    Split trainable parameters into 4 groups:
      muon_decay    — 2D+ matrix params with weight decay       → Muon
      muon_no_decay — 2D+ matrix params without weight decay    → Muon
      adam_decay    — everything else with weight decay         → AdamW
      adam_no_decay — everything else without weight decay      → AdamW

    Returns (muon_decay, muon_no_decay, adam_decay, adam_no_decay)
    """
    muon_decay    = []
    muon_no_decay = []
    adam_decay    = []
    adam_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen base model weights — skip

        decay = _has_weight_decay(name)

        if _is_adamw_only(name, param):
            (adam_decay if decay else adam_no_decay).append(param)
        else:
            (muon_decay if decay else muon_no_decay).append(param)

    return muon_decay, muon_no_decay, adam_decay, adam_no_decay


def _log_param_counts(muon_decay, muon_no_decay, adam_decay, adam_no_decay):
    def n(lst): return sum(p.numel() for p in lst)
    logger.info(
        f"Parameter groups:\n"
        f"  Muon  + weight_decay : {n(muon_decay):>12,}\n"
        f"  Muon  - weight_decay : {n(muon_no_decay):>12,}\n"
        f"  AdamW + weight_decay : {n(adam_decay):>12,}\n"
        f"  AdamW - weight_decay : {n(adam_no_decay):>12,}\n"
        f"  Total trainable      : {n(muon_decay)+n(muon_no_decay)+n(adam_decay)+n(adam_no_decay):>12,}"
    )


# ---------------------------------------------------------------------------
# CombinedOptimizer — wraps Muon + AdamW for HF Trainer
# ---------------------------------------------------------------------------

class CombinedOptimizer(torch.optim.Optimizer):
    """
    Wraps Muon and optional AdamW instances for seamless HuggingFace integration.
    """
    def __init__(self, muon: "torch.optim.Muon", adamw: Optional[AdamW]):
        self.muon  = muon
        self.adamw = adamw
        
        # Expose parameter groups dynamically
        adamw_groups = adamw.param_groups if adamw is not None else []
        self.param_groups = muon.param_groups + adamw_groups
        
        # Pull tracking defaults safely
        self.defaults = adamw.defaults if adamw is not None else muon.defaults

    def step(self, closure=None):
        self.muon.step(closure)
        if self.adamw is not None:
            self.adamw.step(closure)

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {
            "muon":  self.muon.state_dict(),
            "adamw": self.adamw.state_dict() if self.adamw is not None else {},
        }

    def load_state_dict(self, state_dict: dict):
        self.muon.load_state_dict(state_dict["muon"])
        if self.adamw is not None and "adamw" in state_dict and state_dict["adamw"]:
            self.adamw.load_state_dict(state_dict["adamw"])
        
        adamw_groups = self.adamw.param_groups if self.adamw is not None else []
        self.param_groups = self.muon.param_groups + adamw_groups

    @property
    def state(self):
        if self.adamw is not None:
            return {**self.muon.state, **self.adamw.state}
        return self.muon.state

# ---------------------------------------------------------------------------
# Optimizer builder
# ---------------------------------------------------------------------------

def build_optimizer(
    model,
    cfg: TrainConfig,
) -> Union[AdamW, CombinedOptimizer]:
    """
    Build optimizer based on cfg.optimizer_type.

    "adamw"      → single AdamW with decay/no-decay param groups
    "muon_adamw" → CombinedOptimizer(torch.optim.Muon, AdamW)
                   Muon handles 2D+ matrix LoRA weights
                   AdamW handles norms, biases, embeddings
    """

    if cfg.optimizer_type == "adamw":
        return _build_adamw_only(model, cfg)

    elif cfg.optimizer_type == "muon_adamw":
        return _build_muon_adamw(model, cfg)

    else:
        raise ValueError(
            f"Unknown optimizer_type '{cfg.optimizer_type}'. "
            f"Choose 'adamw' or 'muon_adamw'."
        )


def _build_adamw_only(model, cfg: TrainConfig) -> AdamW:
    """Standard AdamW with weight-decay partitioning."""
    decay_params    = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _has_weight_decay(name):
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    optimizer = AdamW(
        [
            {"params": decay_params,    "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_epsilon,
    )

    total = sum(p.numel() for p in decay_params + no_decay_params)
    logger.info(
        f"Optimizer: AdamW | lr={cfg.learning_rate} | "
        f"wd={cfg.weight_decay} | trainable params: {total:,}"
    )
    return optimizer


def _build_muon_adamw(model, cfg: TrainConfig) -> CombinedOptimizer:
    """
    Hybrid Muon + AdamW optimizer with empty-group safety checking.
    """
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "torch.optim.Muon not found. Upgrade to PyTorch >= 2.9."
        )

    muon_decay, muon_no_decay, adam_decay, adam_no_decay = _partition_params(model)
    _log_param_counts(muon_decay, muon_no_decay, adam_decay, adam_no_decay)

    if not muon_decay and not muon_no_decay:
        logger.warning("No 2D matrix parameters found for Muon — falling back to AdamW.")
        return _build_adamw_only(model, cfg)

    # ── 1. Build Muon ───────────────────────────────────────────────────────
    muon_param_groups = []
    if muon_decay:
        muon_param_groups.append({
            "params":       muon_decay,
            "weight_decay": cfg.weight_decay,
            "lr":           cfg.learning_rate,
        })
    if muon_no_decay:
        muon_param_groups.append({
            "params":       muon_no_decay,
            "weight_decay": 0.0,
            "lr":           cfg.learning_rate,
        })

    muon_opt = torch.optim.Muon(
        muon_param_groups,
        lr=cfg.learning_rate,
        momentum=cfg.muon_momentum,
        nesterov=cfg.muon_nesterov,
        ns_steps=cfg.muon_ns_steps,
        eps=cfg.muon_eps,
        weight_decay=cfg.weight_decay,
        adjust_lr_fn=cfg.muon_adjust_lr_fn,
    )

    # ── 2. Build AdamW (with Empty Guard Check) ─────────────────────────────
    adamw_param_groups = []
    if adam_decay:
        adamw_param_groups.append({
            "params":       adam_decay,
            "weight_decay": cfg.weight_decay,
            "lr":           cfg.learning_rate,
        })
    if adam_no_decay:
        adamw_param_groups.append({
            "params":       adam_no_decay,
            "weight_decay": 0.0,
            "lr":           cfg.learning_rate,
        })

    # FIXED: If no parameters exist for AdamW, set to None instead of crashing
    if adamw_param_groups:
        adamw_opt = AdamW(
            adamw_param_groups,
            lr=cfg.learning_rate,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            eps=cfg.adam_epsilon,
        )
        logger.info("Optimizer: Muon + AdamW hybrid initiated successfully.")
    else:
        adamw_opt = None
        logger.info("Optimizer: Muon exclusive mode active (0 parameters mapped to AdamW).")

    return CombinedOptimizer(muon_opt, adamw_opt)

# ---------------------------------------------------------------------------
# Scheduler builder
# ---------------------------------------------------------------------------

def build_scheduler(
    optimizer: Union[AdamW, CombinedOptimizer],
    cfg: TrainConfig,
    total_steps: int,
):
    """
    WSD schedule: Warmup → Stable → cosine Decay.

    Works identically for both AdamW and CombinedOptimizer because:
      - CombinedOptimizer.param_groups exposes all groups (Muon + AdamW)
      - Scheduler applies same relative LR multiplier to all groups
      - Since both use same base lr (via match_rms_adamw), relative scaling is correct

    Args:
        optimizer:    AdamW or CombinedOptimizer
        cfg:          TrainConfig
        total_steps:  Total training steps (computed externally)
    """
    warmup = cfg.warmup_steps if cfg.warmup_steps > 0 else int(total_steps * cfg.warmup_ratio)

    # HF get_scheduler expects an optimizer with .param_groups
    # CombinedOptimizer exposes this correctly
    scheduler = get_scheduler(
        name=cfg.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup,
        num_training_steps=total_steps,
    )

    logger.info(
        f"Scheduler: {cfg.lr_scheduler_type} | "
        f"total_steps={total_steps} | warmup_steps={warmup}"
    )
    return scheduler


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class StopAfterNSteps(TrainerCallback):
    """Stop training exactly after N gradient update steps."""

    def __init__(self, n: int):
        self.n = n

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.n:
            logger.info(f"StopAfterNSteps: reached {self.n} steps — stopping.")
            control.should_training_stop = True


class NERProbeCallback(TrainerCallback):
    """
    Quick NER probe every eval_steps to track if MNTP is actually
    improving bidirectional representations for entity detection.

    Freezes checkpoint, trains a tiny linear head on 500 Arabic NER
    examples, logs F1. Tells you when to stop MNTP (when F1 plateaus).
    """
    def __init__(self, probe_dataset, tokenizer, eval_every: int = 200):
        self.probe_dataset = probe_dataset
        self.tokenizer     = tokenizer
        self.eval_every    = eval_every
        self.history       = []

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_every != 0 or state.global_step == 0:
            return

        # Simple span-level F1 probe — implement based on your NER data format
        # This is a placeholder; replace with your actual probe logic
        logger.info(
            f"[NERProbe] Step {state.global_step} — "
            f"run your NER probe here and log F1"
        )


# ---------------------------------------------------------------------------
# Custom HF Trainer
# ---------------------------------------------------------------------------

class MNTPTrainer(Trainer):
    """
    HuggingFace Trainer with two overrides for MNTP:

    1. _remove_unused_columns → Safely retains only valid modeling columns
    2. _save                  → saves only LoRA adapter, not full 350M model
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.label_names = ["labels"]

    def _remove_unused_columns(self, dataset, description=None):
        """
        Safely handles streaming datasets by enforcing a strict key filter map,
        preventing metadata like 'offset_mapping' from crashing the collator.
        """
        valid_columns = {"input_ids", "attention_mask", "labels", "special_tokens_mask"}
        
        # Define a mapping function to filter extra features on the fly
        def filter_keys(example):
            return {k: v for k, v in example.items() if k in valid_columns}
            
        # map() applies cleanly across both standard and IterableDatasets
        return dataset.map(filter_keys, batched=False)

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving LoRA adapter → {output_dir}")
        self.model.save_pretrained(output_dir)
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
# ---------------------------------------------------------------------------
# Main training entrypoint
# ---------------------------------------------------------------------------

def run_training(cfg: TrainConfig, training_args: TrainingArguments):
    """
    Full MNTP pipeline. Call this from train_mntp.py.

    Args:
        cfg:           TrainConfig (all model/data/optimizer settings)
        training_args: HF TrainingArguments (batch size, output dir, bf16, …)
    """
    set_seed(training_args.seed)

    # ── Imports here to avoid circular deps ──────────────────────────────────
    from modeling_lfm2_bi import Lfm2BiForMaskedLM
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    # ── Tokenizer ────────────────────────────────────────────────────────────
    # ✅ Initialize via unified setup_tokenizer function
    tokenizer = setup_tokenizer(cfg)
    # ── Model ─────────────────────────────────────────────────────────────── 
    dtype_map   = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map.get(cfg.torch_dtype, torch.bfloat16)

    model = Lfm2BiForMaskedLM.from_pretrained(
        cfg.model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=cfg.trust_remote_code,
    )

    # Resize embeddings if mask token was newly added
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))

    # ── LoRA ─────────────────────────────────────────────────────────────────
    lora_config = LoraConfig(
    r=cfg.lora_r,
    lora_alpha=cfg.lora_alpha,
    lora_dropout=cfg.lora_dropout,
    target_modules=cfg.lora_target_modules,
    bias="none",
    init_lora_weights="pissa",
    use_rslora=True,
    modules_to_save=["embed_tokens", "lm_head"], 
)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()

    # ── Dataset ───────────────────────────────────────────────────────────────
    # ✅ Build eager packed blocks and dynamically assign chosen collator mode
    dataset_dict = load_and_tokenize(cfg, tokenizer)
    collator = build_data_collator(cfg, tokenizer)

    # ── Optimizer + Scheduler ────────────────────────────────────────────────
    optimizer  = build_optimizer(model, cfg)
    total_steps = cfg.stop_after_n_steps
    scheduler  = build_scheduler(optimizer, cfg, total_steps)

    # ── Trainer ───────────────────────────────────────────────────────────────
    last_ckpt = None
    if os.path.isdir(training_args.output_dir):
        last_ckpt = get_last_checkpoint(training_args.output_dir)
        if last_ckpt:
            logger.info(f"Resuming from: {last_ckpt}")

    trainer = MNTPTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset_dict["train"],           # ◄─ Changed from dataset to dataset_dict["train"]
    eval_dataset=dataset_dict.get("validation"),   # ◄─ Added validation split tracking
    data_collator=collator,
    processing_class=tokenizer,
    optimizers=(optimizer, scheduler),
    callbacks=[StopAfterNSteps(cfg.stop_after_n_steps)],
)

    # ── Train ─────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info(f"Model        : {cfg.model_name_or_path}")
    logger.info(f"Optimizer    : {cfg.optimizer_type}")
    logger.info(f"LR           : {cfg.learning_rate} ({cfg.lr_scheduler_type})")
    logger.info(f"Steps        : {cfg.stop_after_n_steps}  |  warmup: {cfg.warmup_steps}")
    logger.info(f"Batch/device : {training_args.per_device_train_batch_size}")
    logger.info(f"Grad accum   : {training_args.gradient_accumulation_steps}")
    logger.info(f"LoRA r/alpha : {cfg.lora_r}/{cfg.lora_alpha}")
    logger.info("=" * 60)

    train_result = trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model()

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    logger.info(f"Done | loss={metrics.get('train_loss', 0):.4f}")

    return trainer


