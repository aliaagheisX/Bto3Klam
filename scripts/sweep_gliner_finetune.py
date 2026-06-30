# AI-GENERATED
# Model  : Claude Sonnet 4.6
# Date   : 2026-06-26
# Prompt : adapt sweep_gliner_heads.py for full fine-tuning sweeps (fine_tune=True);
#          sweep over encoder_lr, head_lr (others_lr), focal_loss_gamma;
#          read sweep parameters from YAML config (experiments/2026-06-26_.../configs/sweep_finetune.yaml)

"""
W&B Bayesian sweep for GLiNER full fine-tuning (encoder + heads).

Searches over: learning_rate, others_lr, focal_loss_gamma.
Encoder is unfrozen (fine_tune=True). Trains on a small subset for speed.

Usage:
    uv run python -m scripts.sweep_gliner_finetune <config.yaml>
"""

import json
import os
import random
import sys
import yaml
from functools import partial
from pathlib import Path

import transformers
import wandb
from gliner import GLiNER
from gliner.training import Trainer

WANDB_PROJECT = "arabic-nlp-knowledge-graph"


def load_data(cfg):
    data_root = Path(cfg["data"]["root"])
    search = cfg["search"]

    train = json.loads((data_root / "wojood_train_spans.json").read_text(encoding="utf-8"))
    val = json.loads((data_root / "wojood_val_spans.json").read_text(encoding="utf-8"))

    labels = list({e[-1] for sample in train for e in sample["ner"]})

    subset = search.get("train_subset", 0)
    if subset and subset < len(train):
        train = random.Random(search.get("seed", 42)).sample(train, subset)

    val = [{**s, "ner_labels": labels} for s in val]
    train = [{**s, "ner_labels": labels} for s in train]
    return train, val


def train_one_run(cfg):
    run = wandb.init(
        project=WANDB_PROJECT,
        group=cfg["wandb"]["group"],
    )
    wb_cfg = wandb.config
    model_cfg = cfg["model"]
    search = cfg["search"]

    model = GLiNER.from_config({
        "model_name": model_cfg["base_model"],
        "name": f"gliner-finetune-sweep-{run.id}",
        "max_width": model_cfg.get("max_width", 12),
        "hidden_size": model_cfg["hidden_size"],
        "dropout": model_cfg.get("dropout", 0.4),
        "fine_tune": model_cfg.get("fine_tune", True),
        "subtoken_pooling": model_cfg.get("subtoken_pooling", "first"),
        "span_mode": model_cfg.get("span_mode", "markerV0"),
    })

    train_data, val_data = load_data(cfg)

    output_dir = os.path.join("_sweep_scratch", run.id)
    os.makedirs(output_dir, exist_ok=True)

    training_args = model.create_training_args(
        output_dir=output_dir,
        learning_rate=wb_cfg.learning_rate,
        weight_decay=search.get("weight_decay", 0.01),
        others_lr=wb_cfg.others_lr,
        others_weight_decay=0.0,
        focal_loss_alpha=search.get("focal_loss_alpha", 0.25),
        focal_loss_gamma=wb_cfg.focal_loss_gamma,
        focal_loss_prob_margin=0.0,
        negatives=search.get("negatives", 1.0),
        masking=search.get("masking", "global"),
        per_device_train_batch_size=search["batch_size"],
        per_device_eval_batch_size=search["batch_size"],
        max_steps=search["max_steps"],
        max_grad_norm=1.0,
        lr_scheduler_type="linear",
        warmup_steps=search.get("warmup_steps", 50),
        save_strategy="no",
        load_best_model_at_end=False,
        logging_steps=search["eval_steps"],
        eval_steps=search["eval_steps"],
        eval_strategy="steps",
        report_to="wandb",
        run_name=run.name,
        dataloader_num_workers=2,
    )

    data_collator = model._create_data_collator()

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=data_collator,
    )

    if transformers.__version__ < "5.0.0":
        trainer_kwargs["tokenizer"] = model.data_processor.transformer_tokenizer
    else:
        trainer_kwargs["processing_class"] = model.data_processor.transformer_tokenizer

    Trainer(**trainer_kwargs).train()
    wandb.finish()


def main():
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    sweep = cfg["sweep"]

    sweep_config = {
        "method": "bayes",
        "metric": {"name": "eval/loss", "goal": "minimize"},
        "parameters": cfg["sweep_parameters"],
        "early_terminate": {"type": "hyperband", "min_iter": 3},
    }

    sweep_id = sweep.get("run") or wandb.sweep(sweep=sweep_config, project=WANDB_PROJECT)
    print(f"Sweep ID: {sweep_id}")

    if sweep.get("run") is not None or sweep.get("create", True):
        wandb.agent(
            sweep_id,
            function=partial(train_one_run, cfg),
            project=WANDB_PROJECT,
            count=sweep.get("run_count", 15),
        )


if __name__ == "__main__":
    main()
