<!-- AI-GENERATED
     Model   : Claude Sonnet 4.6
     Date    : 2026-06-19
     Prompt  : "write another md about how model use negatives? focus on match not code"
-->

# GLiNER — How Negatives Work

Source: `external/GLiNER/gliner/modeling/base.py` (`_loss`), `modeling/loss_functions.py`

---

## The Problem

In NER, the number of candidate spans vastly outnumbers the actual entities. For a sentence of *n* tokens with *k* entity types, the model scores *O(n² · k)* (span, label) pairs — but only a handful are true positives. Training naively on all pairs drowns the gradient in easy negatives: "this random 4-gram is not a PERSON" is trivially correct and contributes nothing useful.

---

## The Two-Layer Solution

GLiNER attacks the imbalance at two levels simultaneously:

### Level 1 — Focal Loss (re-weighting)

Every (span, label) pair still participates in the loss, but **easy examples are down-weighted**. The focal term `(1 - p_t)^γ` shrinks the loss contribution of pairs the model already predicts confidently (whether positive or negative). Hard examples — pairs near the decision boundary — receive full gradient. This is borrowed from RetinaNet [Lin et al., 2017].

> Effect: the model stops wasting capacity on obvious non-entities.

### Level 2 — Negative Sampling (dropping)

After focal re-weighting, a **random subset of negative pairs is zeroed out entirely** before the loss is summed. The `negatives` hyperparameter (0–1) is the *probability* that any given negative pair is kept. At `negatives=1.0` all negatives are kept; at `negatives=0.5` roughly half are dropped at random each step.

> Effect: the effective class ratio is directly controlled without changing the data.

---

## The Three Masking Granularities

Where a negative pair is *defined* depends on the `masking` strategy:

| Strategy | A "negative" is… | Mask applied at… |
|---|---|---|
| `global` | any (span, label) pair where label = 0 | individual cell level |
| `label` | any label type that has **no** positive spans in this batch item | entire label row |
| `span` | any span that matches **no** label in this batch item | entire span row |
| `none` | — | no masking, keep all |

**`global`** is the finest-grained: each cell is sampled independently. A label with many negative spans may still keep some and drop others.

**`label`** operates on a row of the score matrix: if entity type `PRODUCT` has zero gold spans in this example, the entire PRODUCT row is randomly dropped as a unit. This prevents the model from seeing meaningless per-span signal for labels that simply don't appear.

**`span`** is the mirror: if a span has no matching gold label at all (pure background text), the entire span column is dropped as a unit. This is appropriate when background spans dominate.

---

## How They Interact

The two mechanisms are **complementary, not redundant**:

- Focal loss handles the *gradient magnitude* — it makes sure hard negatives dominate the update signal even when they are kept.
- Negative sampling handles the *count* — it reduces the sheer number of negative terms that enter the sum, controlling the raw scale of the negative loss.

Running both lets you:
1. Keep `negatives` high (e.g. 1.0) and rely on focal loss alone for re-weighting.
2. Drop `negatives` low (e.g. 0.3) for aggressive subsampling when the span × label space is very large.
3. Mix: moderate subsampling + focal focusing, which is the typical GLiNER default.

---

## What the Model Actually Minimizes

For each kept (span, label) pair the per-element loss is:

```
L = -α_t · (1 - p_t)^γ · log(p_t)
```

where:
- `p_t` = model's predicted probability for the correct class (sigmoid of logit)
- `α_t` = alpha for positives, `(1 - alpha)` for negatives — balances the two classes
- `(1 - p_t)^γ` = focal weight — near zero for confident predictions, near 1 for uncertain ones

The negative sampling mask then multiplies the whole tensor element-wise, zeroing out the dropped negatives before the loss is reduced to a scalar.

---

## Summary

```
All (span, label) pairs
        │
        ▼
  focal_loss_with_logits   ← re-weights by prediction confidence
        │
        ▼
  negative sampling mask   ← randomly drops a fraction of label=0 pairs
  (global / label / span)
        │
        ▼
  element-wise product → sum/mean → scalar loss
```

The `negatives` ratio and `masking` strategy are the main dials. Focal loss parameters (`alpha`, `gamma`) then shape how hard vs. easy examples are weighted within the kept set.