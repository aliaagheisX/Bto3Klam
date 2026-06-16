import json
import logging
import sys
from pathlib import Path
from transformers import TrainingArguments
from trainer import run_training, TrainConfig

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO,
)

# Shared architectural/optimization parameters that BOTH classes need access to
SHARED_FIELDS = {
    "learning_rate", "weight_decay", "adam_beta1", "adam_beta2", 
    "adam_epsilon", "max_grad_norm", "warmup_steps", "warmup_ratio", 
    "lr_scheduler_type", "seed"
}

def load_config(config_path: str):
    """Cleanly routes JSON parameters to TrainConfig and TrainingArguments."""
    with open(config_path) as f:
        raw = json.load(f)

    ta_kwargs = {}
    tc_kwargs = {}

    # Read target parameters from dataclass fields directly to avoid fragile hardcoded lists
    ta_fields = {f.name for f in TrainingArguments.__dataclass_fields__.values()}
    tc_fields = {f.name for f in TrainConfig.__dataclass_fields__.values()}

    for k, v in raw.items():
        # Match against actual underlying class signatures
        if k in ta_fields:
            ta_kwargs[k] = v
        if k in tc_fields:
            tc_kwargs[k] = v
        
        # Fallback security for overlapping configuration variables
        if k in SHARED_FIELDS:
            ta_kwargs[k] = v
            tc_kwargs[k] = v

    # Enforce safe defaults for custom MNTP trainer mechanics
    ta_kwargs.setdefault("remove_unused_columns", False)

    training_args = TrainingArguments(**ta_kwargs)
    train_config = TrainConfig(**tc_kwargs)

    return train_config, training_args

if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "mntp_config.json"
    cfg, training_args = load_config(config_path)
    run_training(cfg, training_args)
