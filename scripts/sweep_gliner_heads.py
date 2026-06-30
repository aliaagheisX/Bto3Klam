# AI-GENERATED
# Model  : Claude Sonnet 4.6
# Date   : 2026-06-25
# Prompt : write script to use wandb sweep to find best learning_rate, weight_decay,
#          dropout (fix base -- dont finetune it) and log it
# Refined: add CLI args (data-root, base model, wandb group); train on a random
#          subset with no checkpoint saving for fast hyperparameter search.
# Refined: read settings from YAML config (configs/sweep_gliner_heads.yaml).

"""
W&B hyperparameter sweep for GLiNER head-only training.

Searches over: learning_rate, weight_decay, dropout
Encoder (base model) is frozen via fine_tune=False in model config.

This is a *fast search* harness: it trains on a random subset for a few steps and
saves nothing — the goal is only to rank hyperparameters before a full long run.

Usage:
    # create sweep and run agents in one call
    uv run python -m scripts.sweep_gliner_heads configs/sweep_gliner_heads.yaml

    # create only (prints sweep ID), then attach agents later/elsewhere
    # set sweep.create: true and sweep.run: null in the yaml, then:
    uv run python -m scripts.sweep_gliner_heads configs/sweep_gliner_heads.yaml
    # set sweep.create: false and sweep.run: <sweep_id> in the yaml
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

SWEEP_CONFIG = {
    "method": "bayes",
    "metric": {
        "name": "eval/loss",
        "goal": "minimize",
    },
    "parameters": {
        "learning_rate": {
            "distribution": "log_uniform_values",
            "min": 1e-5,
            "max": 1e-2,
        },
        "weight_decay": {
            "distribution": "log_uniform_values",
            "min": 1e-6,
            "max": 1e-4,
        },
        "dropout": {
            "values": [0.4, 0.5, 0.6],
        },
    },
    "early_terminate": {
        "type": "hyperband",
        "min_iter": 3,
    },
}


def load_data(cfg):
    data_root = Path(cfg["data"]["root"])
    search = cfg["search"]

    train = json.loads((data_root / "wojood_train_spans.json").read_text(encoding="utf-8"))
    val = json.loads((data_root / "wojood_val_spans.json").read_text(encoding="utf-8"))

    labels = list({e[-1] for sample in train for e in sample["ner"]})

    train_subset = search.get("train_subset", 2000)
    if train_subset and train_subset < len(train):
        train = random.Random(search.get("seed", 42)).sample(train, train_subset)

    val = [{**s, "ner_labels": labels} for s in val]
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
        "name": f"gliner-heads-sweep-{run.id}",
        "max_width": 12,
        "hidden_size": 512,
        "dropout": wb_cfg.dropout,
        "fine_tune": False,
        "subtoken_pooling": "first",
        "span_mode": "markerV0",
    })

    train_data, val_data = load_data(cfg)

    output_dir = os.path.join("_sweep_scratch", run.id)
    os.makedirs(output_dir, exist_ok=True)

    training_args = model.create_training_args(
        output_dir=output_dir,
        learning_rate=wb_cfg.learning_rate,
        weight_decay=wb_cfg.weight_decay,
        per_device_train_batch_size=search["batch_size"],
        per_device_eval_batch_size=search["batch_size"],
        max_steps=search["max_steps"],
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

    sweep_id = sweep.get("run") or  wandb.sweep(sweep=SWEEP_CONFIG, project=WANDB_PROJECT)

    wandb.agent(
        sweep_id,
        function=partial(train_one_run, cfg),
        project=WANDB_PROJECT,
        count=sweep.get("run_count", 20),
    )


if __name__ == "__main__":
    main()
