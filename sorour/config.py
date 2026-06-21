"""
config.py — Master blueprint for custom MNTP parameters.
Matches your JSON schema perfectly so reflection loading never drops a key.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass
class TrainConfig:
    # ── Model ────────────────────────────────────────────────────────────────
    model_name_or_path: str = "LiquidAI/LFM2.5-350M"
    torch_dtype: str        = "bfloat16"
    trust_remote_code: bool = True

    # ── Dataset ──────────────────────────────────────────────────────────────
    dataset_name: str        = "Salesforce/wikitext"
    dataset_config_name: str = "wikitext-2-raw-v1"
    max_seq_length: int      = 512

    # ── MNTP Masking / Collator ──────────────────────────────────────────────
    mlm_probability: float   = 0.15
    mask_token_type: str     = "blank"     # blank | eos | mask
    data_collator_type: str  = "all_mask"  # all_mask | default

    # ── LoRA Architecture ────────────────────────────────────────────────────
    lora_r: int          = 16
    lora_alpha: int      = 16              # ✅ Added to prevent loading drop
    lora_dropout: float  = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj", "out_proj",
    ])

    # ── Optimizer (Shared & Custom) ──────────────────────────────────────────
    optimizer_type: str      = "muon_adamw" # muon_adamw | adamw
    learning_rate: float     = 2e-4
    weight_decay: float      = 0.01
    adam_beta1: float        = 0.9
    adam_beta2: float        = 0.999
    adam_epsilon: float      = 1e-8
    max_grad_norm: float     = 1.0

    # ── Muon Specifics ───────────────────────────────────────────────────────
    muon_momentum: float     = 0.95
    muon_nesterov: bool      = True
    muon_ns_steps: int       = 5
    muon_eps: float          = 1e-7
    muon_adjust_lr_fn: str   = "match_rms_adamw"

    # ── LR Scheduler ─────────────────────────────────────────────────────────
    lr_scheduler_type: str   = "cosine"
    warmup_steps: int        = 100
    warmup_ratio: float      = 0.0

    # ── Training Limits ──────────────────────────────────────────────────────
    stop_after_n_steps: int  = 1000

    # ── Reproducibility ──────────────────────────────────────────────────────
    seed: int = 42

    # ── Weights & Biases Logging ─────────────────────────────────────────────
    use_wandb: bool              = False
    wandb_api_key: str           = ""           # set via config or env var
    wandb_project: str           = "lfm2-mntp"
    wandb_run_name: Optional[str] = None        # auto-generated if None
    wandb_entity: Optional[str]  = None         # your W&B username / team

    # ── HuggingFace Hub Upload ────────────────────────────────────────────────
    push_to_hub: bool            = False
    hub_model_id: str            = ""           # e.g. "omarSorour123/lfm2.5_mntp_arabic"
    hub_token: str               = ""           # HF write token (or set HF_TOKEN env var)
    # Path to modeling_lfm2_bi.py so it can be bundled with the uploaded model.
    # Defaults to the file sitting next to this config at runtime.
    modeling_source_path: str    = "modeling_lfm2_bi.py"
