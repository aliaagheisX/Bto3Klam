<!-- AI-GENERATED
     Model   : Claude Sonnet 4.6
     Date    : 2026-06-26
     Prompt  : create new folder inside experiments call 2026-26-6_gliner-arabert-training-sweeping
               to find best training parameters then run training script with those;
               write README with every finding inside folder
-->

# GLiNER AraBERT — Training Hyperparameter Sweep

**Date:** 2026-06-26  
**Model:** `aubmindlab/bert-base-arabertv02`  
**Dataset:** Wojood (Arabic NER)  
**Goal:** Find the best encoder LR, head LR, and focal-loss gamma before a 30k-step full run.

---

## Sweep Design

**Script:** `scripts/sweep_gliner_finetune.py`  
**Config:** `configs/sweep_finetune.yaml`  
**Method:** W&B Bayesian search + Hyperband early termination (prunes poor runs after 3 evals)

Each trial trains on **2 000 random samples** for **500 steps** (eval every 100).  
Up to **15 trials** — Hyperband will kill ~half early.

### Search space

| Parameter         | Range / Values                  | Fixed |
|-------------------|---------------------------------|-------|
| `learning_rate`   | log-uniform [1e-5, 5e-5]        |       |
| `others_lr`       | log-uniform [1e-4, 5e-4]        |       |
| `focal_loss_gamma`| {1.0, 2.0, 3.0}                 |       |
| `focal_loss_alpha`| 0.25                            | ✓     |
| `weight_decay`    | 0.01                            | ✓     |
| `dropout`         | 0.4                             | ✓     |
| `batch_size`      | 8 (eff. 16 w/ grad_accum=2)     | ✓     |

W&B group: `gliner-arabert-sweep-2026-06-26`

**Run command:**
```bash
conda run -n fast_env python -m scripts.sweep_gliner_finetune \
  experiments/2026-06-26_gliner-arabert-training-sweeping/configs/sweep_finetune.yaml
```

---

## Sweep Results

| Trial | learning_rate | others_lr | focal_gamma | eval_loss @500 | Notes |
|-------|--------------|-----------|-------------|----------------|-------|
| dark-sweep-15 | 4.50e-05 | 4.72e-04 | 3.0 | 1.7541 | finished |
| fanciful-sweep-13 | 3.13e-05 | 1.15e-04 | 3.0 | 2.2859 | finished |
| atomic-sweep-3 | 1.08e-05 | 1.31e-04 | 3.0 | 2.3076 | finished |
| wandering-sweep-7 | 1.77e-05 | 1.10e-04 | 3.0 | 2.3769 | finished |
| northern-sweep-6 | 1.01e-05 | 1.20e-04 | 3.0 | 2.5910 | finished |
| resilient-sweep-4 | 1.15e-05 | 1.01e-04 | 3.0 | 2.7592 | finished |
| stellar-sweep-8 | 1.38e-05 | 1.28e-04 | 3.0 | 3.1376 | failed |
| quiet-sweep-12 | 2.87e-05 | 4.53e-04 | 3.0 | 3.2570 | failed |
| misty-sweep-5 | 1.07e-05 | 3.56e-04 | 3.0 | 3.3459 | failed |
| cool-sweep-1 | 1.10e-05 | 1.42e-04 | 2.0 | 4.0853 | finished |
| revived-sweep-14 | 4.16e-05 | 2.61e-04 | 2.0 | 6.4855 | failed |
| copper-sweep-11 | 2.40e-05 | 1.97e-04 | 1.0 | 7.5613 | failed |
| serene-sweep-2 | 2.34e-05 | 1.74e-04 | 1.0 | 7.6725 | failed |
| copper-sweep-10 | 4.12e-05 | 3.21e-04 | 1.0 | 7.9060 | failed |
| dulcet-sweep-9 | 1.08e-05 | 2.21e-04 | 1.0 | 8.6223 | failed |

---

## Findings

- **Best run:** `dark-sweep-15` (id: `97oulpyo`)
- **Encoder LR:** `4.50e-05`
- **Head LR (others_lr):** `4.72e-04`
- **Focal gamma:** `3.0`
- **Best eval loss:** `1.7541`
- Bayesian search converged: higher `others_lr` relative to encoder LR, consistent with randomly-initialized heads needing a larger step.


---

## Winner Config

```yaml
learning_rate: 4.50e-05
others_lr: 4.72e-04
focal_loss_gamma: 3.0
```

> Full 30k config at `configs/final_best.yaml`.

**Run command:**
```bash
conda run -n fast_env python -m scripts.train_gliner \
  experiments/2026-06-26_gliner-arabert-training-sweeping/configs/final_best.yaml
```

---

## Final Training Run (30 000 steps)

> Populated after final run completes.

| Metric    | @5k | @15k | @30k |
|-----------|-----|------|------|
| span_F1   | —   | —    | —    |
| span_P    | —   | —    | —    |
| span_R    | —   | —    | —    |
| eval_loss | —   | —    | —    |
