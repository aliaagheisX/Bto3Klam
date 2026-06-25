<!-- AI-GENERATED
     Model   : Claude Sonnet 4.6
     Date    : 2026-06-19
     Prompt  : "read @external/GLiNER/gliner/training then summarize and explain how trainer works, write it in docs/claude/gliner_trainer.md"
-->

# GLiNER Trainer — Summary

Source: `external/GLiNER/gliner/training/trainer.py`

A thin but purposeful subclass of HuggingFace's `transformers.Trainer`. It handles OOM resilience, differential learning rates, and loss hyperparameter routing — but pushes all actual loss computation (focal loss, label smoothing, negative sampling) into the model's `forward()`.

---

## `TrainingArguments` (dataclass)

Extends HF's `TrainingArguments` with GLiNER-specific knobs:

| Argument | Purpose |
|---|---|
| `focal_loss_alpha / gamma` | Focal loss params (alpha < 0 disables weighting) |
| `rel_focal_loss_alpha / gamma` | Separate focal loss params for the *relation* head |
| `focal_loss_prob_margin` | Probability margin for focal loss |
| `label_smoothing` | Standard label smoothing |
| `loss_reduction` | `"sum"` / `"mean"` / `"none"` |
| `negatives` | Ratio of negative span samples to keep |
| `masking` | Masking strategy (e.g. `"global"`) |
| `others_lr` | Separate LR for non-encoder params (classification heads) |

---

## Key Methods

### `compute_loss`

Delegates all loss logic to the model itself. Calls:

```python
model(alpha=..., gamma=..., negatives=..., masking=..., **inputs)
```

and pulls `outputs.loss`. The model owns the loss formula; the trainer owns the hyperparameters that feed it.

---

### `training_step`

Standard forward→backward loop with three extras:

1. **Fails loudly** if `labels` is missing in the batch (prevents silent zero-loss training).
2. **OOM recovery**: catches `torch.cuda.OutOfMemoryError` and OOM-flavored `RuntimeError`, skips the batch and clears the cache. All other `RuntimeError`s are re-raised.
3. **Gradient accumulation**: scales loss by `gradient_accumulation_steps` before `accelerator.backward()`.

---

### `create_optimizer`

Builds parameter groups with differential weight decay and optionally differential LR.

**When `others_lr` is set** (two-speed training):

| Group | Parameters | LR | Weight Decay |
|---|---|---|---|
| Encoder (with decay) | `token_rep_layer` + decay params | `learning_rate` | `weight_decay` |
| Encoder (no decay) | `token_rep_layer` biases / LayerNorm | `learning_rate` | 0.0 |
| Other heads (with decay) | non-encoder decay params | `others_lr` | `others_weight_decay` |
| Other heads (no decay) | non-encoder biases / LayerNorm | `others_lr` | 0.0 |

This is a common NER fine-tuning trick: let the encoder backbone learn more slowly than the task-specific heads.

**When `others_lr` is not set**: standard two-group split (decay vs. no-decay) using the main `learning_rate`.

LayerNorm layers and biases are always excluded from weight decay (standard AdamW practice).

---

### `prediction_step`

Minimal eval loop. Runs `compute_loss(return_outputs=True)` under `torch.no_grad()` and returns `(loss, logits, labels)`.

---

### `get_train_dataloader` / `get_eval_dataloader`

Mostly standard HF DataLoader construction. The train loader adds `seed_worker` as `worker_init_fn` to ensure reproducible data shuffling across workers.

---

### `_save` / `save_model`

Uses `model.save_pretrained()` (with optional safetensors). Falls back to `torch.save(state_dict)` if the model lacks that method. Also saves the tokenizer/processor alongside the weights.

---

## Design Summary

```
Trainer
├── TrainingArguments  — loss hyperparams + differential LR config
├── compute_loss       — routes all loss params into model.forward()
├── training_step      — backward + OOM guard + accumulation scaling
├── create_optimizer   — differential LR: encoder vs. heads
├── prediction_step    — eval forward pass, no grad
└── dataloaders        — standard HF + seed_worker for reproducibility
```

The model's `forward()` owns the actual loss computation (focal loss, label smoothing, negative sampling). The Trainer is purely orchestration.
