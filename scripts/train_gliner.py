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
    accelerate launch -m scripts.train_gliner configs/gliner-lfm2.5_mntp_arabic.yaml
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
from transformers import EarlyStoppingCallback
from accelerate import PartialState
from src.evaluation import evaluate_gile_model




class GLiNERTrainer(Trainer):
    def __init__(self, val_data_raw, labels, eval_cfg, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.val_data_raw = val_data_raw
        self.gile_labels = labels
        self.eval_cfg = eval_cfg

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # 1. Run the standard Hugging Face evaluation (calculates standard validation loss)
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        # 2. Run your custom GLiNER evaluation
        # Only run the heavy lifting on the main process if it's not natively distributed
        if self.accelerator.is_main_process:
            results = evaluate_gile_model(
                self.model,
                self.val_data_raw,
                self.gile_labels,
                batch_size=self.eval_cfg.get("batch_size", 32),
                threshold=self.eval_cfg.get("threshold", 0.5),
                multi_label=self.eval_cfg.get("multi_label", False),
                choose_by=self.eval_cfg.get("choose_by", None),
                analysis=False,
            )

            # 3. Inject custom metrics cleanly into the dictionary
            metrics[f"{metric_key_prefix}_span_f1"] = results["f1"]
            metrics[f"{metric_key_prefix}_span_precision"] = results["precision"]
            metrics[f"{metric_key_prefix}_span_recall"] = results["recall"]
            
            print(f"Step {self.state.global_step} | F1={results['f1']:.4f}")

        gathered_metrics = self.accelerator.gather_for_metrics(metrics)
        # IMPORTANT: If gather_for_metrics returns a dict of tensors, 
        # convert them to scalars so Trainer can compare them as floats.
        for k, v in gathered_metrics.items():
            if hasattr(v, "item"):
                gathered_metrics[k] = v.item()
                
        return gathered_metrics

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
    # REFINED [old]: int(os.environ.get("LOCAL_RANK", 0)) != 0 → [new]: PartialState().is_main_process (accelerate)
    if not PartialState().is_main_process:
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





def train(training_cfg: dict, model_cfg: dict, checkpoint_cfg: dict, train_data: list, val_data: list, labels: list[str], eval_cfg: dict, early_stopping_cfg: dict) -> Trainer:
    resume_from = checkpoint_cfg.get("resume_from", None)
    
    model = GLiNER.from_config(model_cfg)
            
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
    
    trainer = GLiNERTrainer(val_data_raw=val_data, labels=labels, eval_cfg=eval_cfg,**trainer_kwargs)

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
    train(training_cfg, model_cfg, checkpoint_cfg, train_data, val_data, labels, eval_cfg, early_stopping_cfg)
    # 4. close wandb
    # REFINED [old]: int(os.environ.get("LOCAL_RANK", 0)) == 0 → [new]: PartialState().is_main_process (accelerate)
    if training_cfg.get("report_to") == "wandb" and PartialState().is_main_process:
        wandb.finish()
