# AI-GENERATED
# Model  : Claude Sonnet 4.6
# Date   : 2026-06-25
# Prompt : write training script copied from experiments/2026-06-25_gliner-w-customer-encoder/0-training.ipynb;
#          read config.yaml with data/model/training/evaluation/checkpoint sections;
#          configurable span F1/precision/recall at validation steps via src/evaluation.py

"""
Train GLiNER from a YAML config.

Usage:
    uv run python -m scripts.train_gliner configs/gliner-lfm2.5_mntp_arabic.yaml

Multi-GPU:
    torchrun --nproc_per_node=2 -m scripts.train_gliner configs/gliner-lfm2.5_mntp_arabic.yaml
"""
import os
import sys
import json
import yaml
import wandb
import transformers
from pathlib import Path
from gliner import GLiNER
from gliner.training import Trainer
from transformers import TrainerCallback, TrainerState, TrainerControl, EarlyStoppingCallback
from src.evaluation import evaluate_gile_model



def load_data(data_cfg: dict) -> tuple[list, list, list[str]]:
    train_path = Path(data_cfg["train_path"])
    val_path = Path(data_cfg["val_path"])

    train_data = json.loads(train_path.read_text(encoding="utf-8"))
    val_data = json.loads(val_path.read_text(encoding="utf-8"))

    labels = list({e[-1] for sample in train_data for e in sample["ner"]})
    val_data = [{**sample, "ner_labels": labels} for sample in val_data]
    train_data = [{**sample, "ner_labels": labels} for sample in train_data]
    
    return train_data, val_data, labels



def setup_wandb(training_cfg: dict, model_cfg: dict) -> None:
    wandb_cfg = training_cfg.get("wandb", {})
    if training_cfg.get("report_to") != "wandb":
        return
    # for multiprocessing
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank != 0:
        return

    if wandb_cfg.get("project"):
        os.environ["WANDB_PROJECT"] = wandb_cfg["project"]
    if wandb_cfg.get("group"):
        os.environ["WANDB_RUN_GROUP"] = wandb_cfg["group"]

    wandb.init(
        project=wandb_cfg.get("project", "arabic-nlp-knowledge-graph"),
        name=wandb_cfg.get("name", model_cfg.get("name")),
        tags=wandb_cfg.get("tags", []),
        group=wandb_cfg.get("group"),
    )



class SpanF1Callback(TrainerCallback):
    def __init__(self, val_data, labels, eval_cfg: dict):
        self.val_data = val_data
        self.labels = labels
        self.batch_size = eval_cfg.get("batch_size", 32)
        self.threshold = eval_cfg.get("threshold", 0.5)

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, model, metrics=None, **kwargs):
        if int(os.environ.get("LOCAL_RANK", 0)) != 0:
            if metrics is not None:
                metrics["eval_span_f1"] = 0.0
                metrics["eval_span_precision"] = 0.0
                metrics["eval_span_recall"] = 0.0
            return
        
        results = evaluate_gile_model(
            model, self.val_data, self.labels,
            batch_size=self.batch_size,
            threshold=self.threshold,
            analysis=False,
        )
        # feed span metrics back into Trainer's metrics dict so
        # metric_for_best_model / EarlyStoppingCallback can select on them
        if metrics is not None:
            metrics["eval_span_f1"] = results["f1"]
            metrics["eval_span_precision"] = results["precision"]
            metrics["eval_span_recall"] = results["recall"]
        if wandb.run:
            wandb.log({
                "eval/span_f1": results["f1"],
                "eval/span_precision": results["precision"],
                "eval/span_recall": results["recall"],
            }, step=state.global_step)
        print(f"Step {state.global_step} | F1={results['f1']:.4f}  P={results['precision']:.4f}  R={results['recall']:.4f}")



def train(model_cfg: dict, checkpoint_cfg: dict, train_data: list, val_data: list, labels: list[str], eval_cfg: dict, early_stopping_cfg: dict) -> Trainer:
    resume_from = checkpoint_cfg.get("resume_from", None)
    
    # 1. Initialize standard model
    model = GLiNER.from_config(model_cfg)
    
    # 2. Intercept and patch load_state_dict to fix the key mismatch dynamically
    original_load_state_dict = model.load_state_dict
    
    def patched_load_state_dict(state_dict, strict=True, **kwargs):
        fixed_state_dict = {}
        for k, v in state_dict.items():
            # Re-append the "model." prefix if GLiNER stripped it
            if not k.startswith("model."):
                fixed_state_dict[f"model.{k}"] = v
            else:
                fixed_state_dict[k] = v
                
        # Force strict=False to ensure it loads even if there are edge-case wrapper mismatches
        return original_load_state_dict(fixed_state_dict, strict=False, **kwargs)
        
    model.load_state_dict = patched_load_state_dict
    
    kwargs = {k: v for k, v in training_cfg.items() if k != "wandb"}
    training_args = model.create_training_args(**kwargs)
    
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

    trainer = Trainer(**trainer_kwargs)
    trainer.add_callback(SpanF1Callback(val_data, labels, eval_cfg))

    if early_stopping_cfg.get("enabled", False):
        trainer.add_callback(EarlyStoppingCallback(
            early_stopping_patience=early_stopping_cfg.get("patience", 3),
            early_stopping_threshold=early_stopping_cfg.get("threshold", 0.0),
        ))

    trainer.train(resume_from_checkpoint=resume_from)


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1])
    cfg = yaml.safe_load(cfg_path.read_text())

    model_cfg = cfg["model"]
    training_cfg = cfg["training"]
    eval_cfg = cfg.get("evaluation", {})
    checkpoint_cfg = cfg.get("checkpoint", {})
    early_stopping_cfg = cfg.get("early_stopping", {})


    # 1. load data
    train_data, val_data, labels = load_data(cfg["data"])
    # 2. start wandb
    setup_wandb(training_cfg, model_cfg)
    # 3. train
    train(model_cfg, checkpoint_cfg, train_data, val_data, labels, eval_cfg, early_stopping_cfg)
    # 4. close wandb
    if training_cfg.get("report_to") == "wandb" and int(os.environ.get("LOCAL_RANK", 0)) == 0:
        wandb.finish()
