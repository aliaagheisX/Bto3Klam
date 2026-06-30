# AI-GENERATED
# Model  : Claude Sonnet 4.6
# Date   : 2026-06-24
# Prompt : Extract filter_nested_spans and evaluate_gile_model from experiments/2026-06-20_gliner-w-arabert/1-evaluation.ipynb into src/evaluation.py
from gliner.model import BaseGLiNER
from collections import defaultdict
from tqdm.auto import tqdm


def filter_nested_spans(predictions, choose_by="length"):
    """Filter duplicate/nested spans from model predictions.

    choose_by: "length" keeps the longest span; "score" keeps the highest-scored span.
    """
    sorting_key = {
        "length": lambda x: (x["end"] - x["start"], x.get("score", 0)),
        "score": lambda x: (x.get("score", 0), x["end"] - x["start"]),
    }
    sorted_preds = sorted(predictions, key=sorting_key[choose_by], reverse=True)

    filtered_preds = []
    for current in sorted_preds:
        is_nested = any(
            current["start"] >= accepted["start"] and current["end"] <= accepted["end"]
            for accepted in filtered_preds
        )
        if not is_nested:
            filtered_preds.append(current)

    return sorted(filtered_preds, key=lambda x: x["start"])


def evaluate_gile_model( model: BaseGLiNER, val_data, labels,
    batch_size=32,
    threshold=0.5,
    analysis=True,
    choose_by=None,
    multi_label=True,
):
    """Evaluate a GLiNER model against span-annotated data.

    Returns a dict with tp/fp/fn, precision/recall/f1, ypred, and (if analysis=True)
    four error-breakdown buckets: class_confusion, span_confusion, nested_confusion,
    unmatched_fp, unmatched_fn.
    """
    ypred = []
    total_tp = total_fp = total_fn = 0

    class_confusion = defaultdict(lambda: defaultdict(int))
    span_confusion = []
    nested_confusion = []
    unmatched_fp = []
    unmatched_fn = []

    for start_index in tqdm(range(0, len(val_data), batch_size)):
        samples = val_data[start_index : start_index + batch_size]

        xs = [" ".join(s["tokenized_text"]) for s in samples]
        ys_pred = model.inference(
            xs,
            labels,
            flat_ner=False,
            multi_label=multi_label,
            batch_size=batch_size,
            threshold=threshold,
        )
        if choose_by:
            ys_pred = [filter_nested_spans(p, choose_by) for p in ys_pred]

        ypred.extend(ys_pred)

        for local_idx, (sample, y_pred) in enumerate(zip(samples, ys_pred)):
            text = " ".join(sample["tokenized_text"])
            # =================================================
            # Evaluation Metrics
            # =================================================
            true_spans = set(tuple(ner) for ner in sample["ner"])
            spans_pred = set(
                (
                    text[: span["start"]].count(" "),
                    text[: span["end"]].count(" "),
                    span["label"],
                )
                for span in y_pred
            )

            tp = true_spans & spans_pred
            fp = spans_pred - true_spans
            fn = true_spans - spans_pred

            total_tp += len(tp)
            total_fp += len(fp)
            total_fn += len(fn)

            # =================================================
            # Error Analysis
            # =================================================
            if not analysis:
                continue

            matched_fp = set()
            matched_fn = set()

            for fp_start, fp_end, fp_label in fp:
                # 1. identical span, wrong label
                same_span_diff_class = [
                    t for t in fn
                    if t[0] == fp_start and t[1] == fp_end and t[2] != fp_label
                ]
                if same_span_diff_class:
                    for _, _, t_label in same_span_diff_class:
                        class_confusion[t_label][fp_label] += 1
                    matched_fp.add((fp_start, fp_end, fp_label))
                    matched_fn.update(same_span_diff_class)
                    continue

                # 2. same label, overlapping but not identical span
                overlapping_same_class = [
                    t for t in fn
                    if t[2] == fp_label
                    and not (t[0] == fp_start and t[1] == fp_end)
                    and t[0] <= fp_end and fp_start <= t[1]
                ]
                if overlapping_same_class:
                    span_confusion.append([
                        {"true": t, "pred": (fp_start, fp_end, fp_label), "idx": local_idx + start_index}
                        for t in overlapping_same_class
                    ])
                    matched_fp.add((fp_start, fp_end, fp_label))
                    matched_fn.update(overlapping_same_class)
                    continue

                # 3. predicted span nested inside a true span, wrong label
                nested_wrong_class = [
                    t for t in fn
                    if t[2] != fp_label
                    and t[0] <= fp_start and fp_end <= t[1]
                    and not (t[0] == fp_start and t[1] == fp_end)
                ]
                if nested_wrong_class:
                    nested_confusion.append([
                        {"true": t, "pred": (fp_start, fp_end, fp_label), "idx": local_idx + start_index}
                        for t in nested_wrong_class
                    ])
                    matched_fp.add((fp_start, fp_end, fp_label))
                    matched_fn.update(nested_wrong_class)
                    continue

            unmatched_fp.extend(
                {"fp": f, "idx": local_idx + start_index}
                for f in fp if f not in matched_fp
            )
            unmatched_fn.extend(
                {"fn": t, "idx": local_idx + start_index}
                for t in fn if t not in matched_fn
            )

    precision = total_tp / (total_tp + total_fp + 1e-6)
    recall = total_tp / (total_tp + total_fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

    return {
        "ypred": ypred,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "class_confusion": class_confusion,
        "span_confusion": span_confusion,
        "nested_confusion": nested_confusion,
        "unmatched_fp": unmatched_fp,
        "unmatched_fn": unmatched_fn,
    }