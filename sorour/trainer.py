"""
trainer.py — Optimizer, scheduler, and training loop for MNTP.
Fully debugged: Fixes double wandb logging, missing loss metrics, and PEFT save/merge states.
Optimized: Resolved WandB metric missing error and fixed Embedding/LM_Head OOM issues.
"""

import json
import logging
import os
import random
import shutil
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from torch.optim import AdamW
from transformers import (
    Trainer,
    TrainerCallback,
    TrainingArguments,
    get_scheduler,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from config import TrainConfig  
from data import setup_tokenizer, load_and_tokenize, build_data_collator

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Parameter partitioning
# ──────────────────────────────────────────────────────────────────────────────

_ADAMW_ONLY_PATTERNS = {
    "embed",           # token embedding table
    "norm",            # all layer norms
    "bias",            # all bias vectors
    "lm_head",         # output projection tied to embeddings
}

_NO_DECAY_PATTERNS = {
    "bias",
    "layer_norm.weight",
    "layernorm.weight",
    "norm.weight",
    "embedding_norm.weight",
}


def _is_adamw_only(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return True
    return any(pat in name.lower() for pat in _ADAMW_ONLY_PATTERNS)


def _has_weight_decay(name: str) -> bool:
    return not any(pat in name.lower() for pat in _NO_DECAY_PATTERNS)


def _partition_params(model) -> Tuple[List, List, List, List]:
    muon_decay    = []
    muon_no_decay = []
    adam_decay    = []
    adam_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  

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


# ──────────────────────────────────────────────────────────────────────────────
# CombinedOptimizer
# ──────────────────────────────────────────────────────────────────────────────

class CombinedOptimizer(torch.optim.Optimizer):
    def __init__(self, muon: "torch.optim.Muon", adamw: Optional[AdamW]):
        self.muon  = muon
        self.adamw = adamw
        
        adamw_groups = adamw.param_groups if adamw is not None else []
        self.param_groups = muon.param_groups + adamw_groups
        self.defaults = adamw.defaults if adamw is not None else muon.defaults

    def step(self, closure=None):
        loss = self.muon.step(closure)
        if self.adamw is not None:
            self.adamw.step(closure)
        return loss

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


def build_optimizer(model, cfg: TrainConfig) -> Union[AdamW, CombinedOptimizer]:
    if cfg.optimizer_type == "adamw":
        return _build_adamw_only(model, cfg)
    elif cfg.optimizer_type == "muon_adamw":
        return _build_muon_adamw(model, cfg)
    else:
        raise ValueError(f"Unknown optimizer_type '{cfg.optimizer_type}'")


def _build_adamw_only(model, cfg: TrainConfig) -> AdamW:
    decay_params    = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _has_weight_decay(name):
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    return AdamW(
        [
            {"params": decay_params,    "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_epsilon,
    )


def _build_muon_adamw(model, cfg: TrainConfig) -> CombinedOptimizer:
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError("torch.optim.Muon not found. Upgrade to PyTorch >= 2.9.")

    muon_decay, muon_no_decay, adam_decay, adam_no_decay = _partition_params(model)
    _log_param_counts(muon_decay, muon_no_decay, adam_decay, adam_no_decay)

    if not muon_decay and not muon_no_decay:
        logger.warning("No 2D matrix parameters found for Muon — falling back to AdamW.")
        return _build_adamw_only(model, cfg)

    muon_param_groups = []
    if muon_decay:
        muon_param_groups.append({"params": muon_decay, "weight_decay": cfg.weight_decay, "lr": cfg.learning_rate})
    if muon_no_decay:
        muon_param_groups.append({"params": muon_no_decay, "weight_decay": 0.0, "lr": cfg.learning_rate})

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

    adamw_param_groups = []
    if adam_decay:
        adamw_param_groups.append({"params": adam_decay, "weight_decay": cfg.weight_decay, "lr": cfg.learning_rate})
        
    # FIX: Changed 'adamw_no_decay' to 'adam_no_decay' here
    if adam_no_decay:
        adamw_param_groups.append({"params": adam_no_decay, "weight_decay": 0.0, "lr": cfg.learning_rate})

    if adamw_param_groups:
        adamw_opt = AdamW(adamw_param_groups, lr=cfg.learning_rate, betas=(cfg.adam_beta1, cfg.adam_beta2), eps=cfg.adam_epsilon)
        logger.info("Optimizer: Muon + AdamW hybrid initiated successfully.")
    else:
        adamw_opt = None
        logger.info("Optimizer: Muon exclusive mode active.")

    return CombinedOptimizer(muon_opt, adamw_opt)

def build_scheduler(optimizer: Union[AdamW, CombinedOptimizer], cfg: TrainConfig, total_steps: int):
    warmup = cfg.warmup_steps if cfg.warmup_steps > 0 else int(total_steps * cfg.warmup_ratio)
    return get_scheduler(
        name=cfg.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup,
        num_training_steps=total_steps,
    )

# ──────────────────────────────────────────────────────────────────────────────
# Callbacks & Custom Trainer
# ──────────────────────────────────────────────────────────────────────────────

class StopAfterNSteps(TrainerCallback):
    def __init__(self, n: int):
        self.n = n
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.n:
            control.should_training_stop = True


class MNTPTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.label_names = ["labels"]

    def _remove_unused_columns(self, dataset, description=None):
        valid_columns = {"input_ids", "attention_mask", "labels", "special_tokens_mask"}
        columns_to_remove = [col for col in dataset.column_names if col not in valid_columns]
        if columns_to_remove:
            return dataset.remove_columns(columns_to_remove)
        return dataset

    def _save(self, output_dir=None, state_dict=None):
        """FIXED: Cleanly serializes both LoRA layers without corruption."""
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving safely to {output_dir}")
        
        self.model.save_pretrained(output_dir, safe_serialization=True)
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _setup_wandb(cfg: TrainConfig) -> None:
    try:
        import wandb
        api_key = os.environ.get("WANDB_API_KEY") or cfg.wandb_api_key or None
        if api_key:
            wandb.login(key=api_key, relogin=False)
        wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            entity=cfg.wandb_entity or None,
            config={
                "model": cfg.model_name_or_path,
                "lora_r": cfg.lora_r,
                "lora_alpha": cfg.lora_alpha,
                "optimizer": cfg.optimizer_type,
                "lr": cfg.learning_rate,
                "steps": cfg.stop_after_n_steps,
            },
            resume="allow",
        )
    except ImportError:
        logger.warning("wandb not installed.")


def _push_merged_to_hub(merged_model, tokenizer, cfg: TrainConfig, modeling_source_path: str) -> None:
    try:
        from huggingface_hub import HfApi, login
        token = os.environ.get("HF_TOKEN") or cfg.hub_token or None
        if token:
            login(token=token)

        upload_dir = os.path.join(os.path.dirname(cfg.modeling_source_path) or ".", "merged_upload")
        os.makedirs(upload_dir, exist_ok=True)

        merged_model.save_pretrained(upload_dir, safe_serialization=True)
        tokenizer.save_pretrained(upload_dir)

        config_path = os.path.join(upload_dir, "config.json")
        with open(config_path) as f:
            config_data = json.load(f)
        config_data["auto_map"] = {"AutoModelForMaskedLM": "modeling_lfm2_bi.Lfm2BiForMaskedLM"}
        config_data["architectures"] = ["Lfm2BiForMaskedLM"]
        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2)

        if os.path.isfile(modeling_source_path):
            shutil.copy(modeling_source_path, os.path.join(upload_dir, "modeling_lfm2_bi.py"))

        api = HfApi()
        api.create_repo(repo_id=cfg.hub_model_id, exist_ok=True, repo_type="model")
        api.upload_folder(folder_path=upload_dir, repo_id=cfg.hub_model_id, repo_type="model")
        logger.info(f"🚀 Merged model pushed to HuggingFace Hub.")
    except Exception as e:
        logger.error(f"Failed pushing to Hub: {e}")

# ──────────────────────────────────────────────────────────────────────────────
# Main Entrypoint
# ──────────────────────────────────────────────────────────────────────────────

def run_training(cfg: TrainConfig, training_args: TrainingArguments):
    seed = cfg.seed
    _seed_everything(seed)
    set_seed(seed)

    # ── FIXED: Allow HF Trainer to report natively to WandB ──
    if cfg.use_wandb:
        training_args.report_to = ["wandb"]
        _setup_wandb(cfg)
    else:
        training_args.report_to = []
        os.environ["WANDB_DISABLED"] = "true"

    from modeling_lfm2_bi import Lfm2BiForMaskedLM
    from peft import LoraConfig, get_peft_model

    tokenizer = setup_tokenizer(cfg)
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map.get(cfg.torch_dtype, torch.bfloat16)

    model = Lfm2BiForMaskedLM.from_pretrained(
        cfg.model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=cfg.trust_remote_code,
    )

    # ── FIXED: No vocabulary resize required since mask token reuses an existing token ──
    # if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
    #     model.resize_token_embeddings(len(tokenizer))

    # LoRA Configuration
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        init_lora_weights="pissa",
        use_rslora=True,
        # ── FIXED: Stripped embed_tokens and lm_head from modules_to_save to resolve CUDA OOM ──
        modules_to_save=None, 
    )
    model = get_peft_model(model, lora_config)
    
    # ── FIXED: Removed manual embedding gradient overrides ──
    # model.get_input_embeddings().requires_grad_(True)
    # model.get_output_embeddings().requires_grad_(True)

    model.print_trainable_parameters()

    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()

    dataset_dict = load_and_tokenize(cfg, tokenizer)
    collator     = build_data_collator(cfg, tokenizer)

    optimizer   = build_optimizer(model, cfg)
    total_steps = cfg.stop_after_n_steps
    scheduler   = build_scheduler(optimizer, cfg, total_steps)

    last_ckpt = None
    if os.path.isdir(training_args.output_dir):
        last_ckpt = get_last_checkpoint(training_args.output_dir)

    training_args.push_to_hub = False
    
    trainer = MNTPTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset_dict["train"],
        eval_dataset=dataset_dict.get("validation"),
        data_collator=collator,
        processing_class=tokenizer,
        optimizers=(optimizer, scheduler),
        callbacks=[StopAfterNSteps(cfg.stop_after_n_steps)],
    )

    # Execute training loop
    train_result = trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model()

    # Stripped duplicate .unload() call preventing merge crash
    merged_dir = os.path.join(training_args.output_dir, "merged")
    logger.info("Merging adapter weights...")
    try:
        merged_model = trainer.model.merge_and_unload()
        merged_model.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        logger.info(f"Successfully saved to {merged_dir}")
    except Exception as e:
        logger.warning(f"Merging failed directly. Fallback saving base state. Info: {e}")
        merged_model = getattr(model, "base_model", model)
        if hasattr(merged_model, "model"):
            merged_model = merged_model.model

    if cfg.push_to_hub and merged_model is not None:
        _push_merged_to_hub(
            merged_model=merged_model,
            tokenizer=tokenizer,
            cfg=cfg,
            modeling_source_path=cfg.modeling_source_path,
        )

    if cfg.use_wandb:
        import wandb
        wandb.finish()

    return trainer
