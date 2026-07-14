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
import torch
import wandb
import random
import transformers
import types
from pathlib import Path
from gliner import GLiNER
from gliner.training import Trainer, TrainingArguments
from transformers import EarlyStoppingCallback
from accelerate import PartialState
from src.evaluation import evaluate_gile_model
from transformers import TrainerCallback, TrainerState, TrainerControl, EarlyStoppingCallback
from gliner.data_processing.collator import SpanDataCollator

ARABIC_TO_HINDI = str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩')


def load_data(data_cfg: dict) -> tuple[list, list, list[str]]:
    train_path = Path(data_cfg["train_path"])
    val_path = Path(data_cfg["val_path"])

    train_data = json.loads(train_path.read_text(encoding="utf-8"))
    val_data = json.loads(val_path.read_text(encoding="utf-8"))

    labels = sorted({e[-1] for sample in train_data for e in sample["ner"]})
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




# ======================= Data players ===========================
# --- 1. span-aware augmentation on a single raw example -------------------
def augment_example(example, entity_type_to_entities, aug_prob=0.5, num_aug_prob=0.5):
    src = example["tokenized_text"]

    # left-to-right; on ties the wider span comes first so a parent is seen
    # before anything nested inside it
    ner = sorted(([int(a), int(b), lab] for a, b, lab in example["ner"]),
                 key=lambda s: (s[0], -s[1]))

    out_tokens = []
    out_ner    = []
    last        = 0    # next original token index not yet emitted
    offset      = 0    # new_pos - orig_pos for everything at/after `last`
    covered_end = -1   # rightmost original index swallowed by a replaced span

    for start, end, label in ner:
        # nested / overlapping a span we already rewrote -> its tokens are gone
        if start <= covered_end:
            continue

        pool = entity_type_to_entities.get(label)
        new_tokens = random.choice(pool).split() if pool and random.random() <= aug_prob else None

        if new_tokens:
            out_tokens.extend(src[last:start])            # untouched gap before the span
            out_tokens.extend(new_tokens)                 # the swapped-in entity
            new_start = start + offset
            new_end   = new_start + len(new_tokens) - 1
            last        = end + 1
            offset     += len(new_tokens) - (end - start + 1)
            covered_end = end
        else:
            new_start, new_end = start + offset, end + offset

        out_ner.append([new_start, new_end, label])

    out_tokens.extend(src[last:])                          # trailing untouched tokens
    # --- Phase 2: Number Replacement Augmentation ---
    final_tokens = []
    for token in out_tokens:
        # Check if the token contains standard digits
        if any(char in '0123456789' for char in token) and random.random() <= num_aug_prob:
                token = token.translate(ARABIC_TO_HINDI)
        final_tokens.append(token)

    return {**example, "tokenized_text": final_tokens, "ner": out_ner}

# --- 2. collator that augments the batch before the normal collation ------
class AugmentSpanDataCollator(SpanDataCollator):
    def __init__(self, *args, entity_type_to_entities=None, aug_prob=0.5, num_aug_prob=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.entity_type_to_entities = entity_type_to_entities or {}
        self.aug_prob = aug_prob
        self.num_aug_prob = num_aug_prob
        self.augment  = True                              # toggle off for eval

    def __call__(self, input_x, *args, **kwargs):
        if self.augment:
            input_x = [augment_example(x, self.entity_type_to_entities, self.aug_prob, self.num_aug_prob)
                       for x in input_x]
        return super().__call__(input_x, *args, **kwargs)


class AugTrainer(Trainer):
    def evaluation_loop(self, *args, **kwargs):
        # REFINED [old]: if not self.args.get("augment", False) → [new]: isinstance(self.data_collator, AugmentSpanDataCollator) (TrainingArguments has no .get; augmentation state lives on the collator)
        if not isinstance(self.data_collator, AugmentSpanDataCollator):
            return super().evaluation_loop(*args, **kwargs)

        self.data_collator.augment = False
        try:
            return super().evaluation_loop(*args, **kwargs)
        finally:
            self.data_collator.augment = True
# ======================= Evaluators ===========================
class SpanF1Callback(TrainerCallback):
    def __init__(self, val_data, labels, eval_cfg: dict, prefix="eval"):
        self.val_data = val_data
        self.labels = labels
        self.eval_cfg = eval_cfg
        self.prefix = prefix

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, model, metrics=None, **kwargs):
        if not PartialState().is_main_process:
            if metrics is not None:
                metrics[f"{self.prefix}_span_f1"] = 0.0
                metrics[f"{self.prefix}_span_precision"] = 0.0
                metrics[f"{self.prefix}_span_recall"] = 0.0
            return
        
        results = evaluate_gile_model(
            model, self.val_data, self.labels,
            batch_size=self.eval_cfg.get("batch_size", 32),
            threshold=self.eval_cfg.get("threshold", 0.5),
            choose_by=None,
            multi_label=False,
            analysis=False,
        )
        # feed span metrics back into Trainer's metrics dict so
        # metric_for_best_model / EarlyStoppingCallback can select on them
        if metrics is not None:
            metrics[f"{self.prefix}_span_f1"] = results["f1"]
            metrics[f"{self.prefix}_span_precision"] = results["precision"]
            metrics[f"{self.prefix}_span_recall"] = results["recall"]
        if wandb.run:
            wandb.log({
                f"{self.prefix}/span_f1": results["f1"],
                f"{self.prefix}/span_precision": results["precision"],
                f"{self.prefix}/span_recall": results["recall"],
            }, step=state.global_step)
        print(f"Step {state.global_step} | F1={results['f1']:.4f}  P={results['precision']:.4f}  R={results['recall']:.4f}")


def train(training_cfg: dict, model_cfg: dict, checkpoint_cfg: dict, aug_cfg: dict, train_data: list, val_data: list, labels: list[str], eval_cfg: dict, early_stopping_cfg: dict) -> Trainer:
    resume_from = checkpoint_cfg.get("resume_from", None)
    
    model = GLiNER.from_config(model_cfg)
    
    if resume_from:
        resume_from_pth = Path(resume_from)
        state_dict = torch.load(resume_from_pth / "pytorch_model.bin", weights_only=True, map_location="cpu")
        state_dict = {f"model.{k}": v for k,v in state_dict.items()}
        model.load_state_dict(state_dict)
            
    kwargs = {k: v for k, v in training_cfg.items() if k != "wandb"}
    training_args = model.create_training_args(**kwargs)
    
    if aug_cfg.get("enabled", False):
        entity_type_to_entities = json.loads(Path(aug_cfg.get("entity_type_to_entities")).read_text(encoding="utf-8"))
        # --- 3. override the model's collator factory (the method you selected) ----
        def _create_augment_collator(self, **kwargs):
            return AugmentSpanDataCollator(
                self.config,
                data_processor=self.data_processor,
                prepare_labels=True,
                entity_type_to_entities=entity_type_to_entities,   # your dict from the notebook
                aug_prob=aug_cfg.get("aug_prob", 0.5),
                num_aug_prob=aug_cfg.get("num_aug_prob", 0.5),
                **kwargs,
            )
        model._create_data_collator = types.MethodType(_create_augment_collator, model)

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
    
    trainer = AugTrainer(**trainer_kwargs)
    trainer.add_callback(SpanF1Callback(val_data, labels, eval_cfg))
    if eval_cfg.get("ood_path", None):
        # REFINED [old]: json.loads(Path(eval_cfg.get("ood_path").read_text(...))) → [new]: json.loads(Path(eval_cfg.get("ood_path")).read_text(...)) (read_text was called on the str path, not the Path)
        ood_val = json.loads(Path(eval_cfg.get("ood_path")).read_text(encoding="utf-8"))
        # REFINED [old]: SpanF1Callback(val_data, ...) → [new]: SpanF1Callback(ood_val, ...) (OOD callback must evaluate the OOD set, not the in-domain val set)
        trainer.add_callback(SpanF1Callback(ood_val, labels, eval_cfg, "oodeval"))
        
    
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
    aug_cfg = cfg.get("augmentation", {})


    # 1. load data
    train_data, val_data, labels = load_data(cfg["data"])
    # 2. start wandb
    setup_wandb(training_cfg, model_cfg)
    # 3. train
    train(training_cfg, model_cfg, checkpoint_cfg, aug_cfg, train_data, val_data, labels, eval_cfg, early_stopping_cfg)
    # 4. close wandb
    # REFINED [old]: int(os.environ.get("LOCAL_RANK", 0)) == 0 → [new]: PartialState().is_main_process (accelerate)
    if training_cfg.get("report_to") == "wandb" and PartialState().is_main_process:
        wandb.finish()
