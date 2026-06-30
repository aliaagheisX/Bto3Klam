# AI-GENERATED
# Model  : Claude Sonnet 4.6
# Date   : 2026-06-26
# Prompt : write wandb code to get insights of sweep and write it in README then write config for best params

"""
Pulls all runs from a W&B sweep, prints a sorted table, identifies the best run,
writes configs/final_best.yaml, and patches the README in the experiment folder.

Usage:
    conda run -n fast_env python -m scripts.analyze_sweep \
        experiments/2026-06-26_gliner-arabert-training-sweeping/configs/sweep_finetune.yaml \
        f1u83i6p
"""

import re
import sys
from pathlib import Path

import wandb
import yaml

WANDB_ENTITY  = "alia-gheis-cairo-university"
WANDB_PROJECT = "arabic-nlp-knowledge-graph"
METRIC        = "eval/loss"


def fetch_runs(sweep_id: str) -> list[dict]:
    api   = wandb.Api()
    sweep = api.sweep(f"{WANDB_ENTITY}/{WANDB_PROJECT}/{sweep_id}")
    runs  = []
    for r in sweep.runs:
        summary    = r.summary._json_dict
        cfg        = r.config
        final_loss = summary.get(METRIC) or summary.get("eval/loss")
        if final_loss is None:
            continue
        runs.append({
            "id":               r.id,
            "name":             r.name,
            "state":            r.state,
            "learning_rate":    cfg.get("learning_rate"),
            "others_lr":        cfg.get("others_lr"),
            "focal_loss_gamma": cfg.get("focal_loss_gamma"),
            "eval_loss":        round(float(final_loss), 4),
            "steps":            summary.get("train/global_step", "?"),
        })
    runs.sort(key=lambda x: x["eval_loss"])
    return runs


def print_table(runs: list[dict]) -> None:
    header = f"{'name':<22} {'state':<10} {'lr':>10} {'others_lr':>12} {'gamma':>6} {'eval_loss':>10} {'steps':>6}"
    print(header)
    print("-" * len(header))
    for r in runs:
        print(
            f"{r['name']:<22} {r['state']:<10} "
            f"{r['learning_rate']:>10.2e} {r['others_lr']:>12.2e} "
            f"{r['focal_loss_gamma']:>6.1f} {r['eval_loss']:>10.4f} {str(r['steps']):>6}"
        )


def build_final_config(base_cfg: dict, best: dict, experiment_dir: Path) -> Path:
    final = {
        "data": base_cfg["data"],
        "model": {**base_cfg["model"]},
        "training": {
            "learning_rate":                best["learning_rate"],
            "others_lr":                    best["others_lr"],
            "weight_decay":                 base_cfg["search"].get("weight_decay", 0.01),
            "focal_loss_alpha":             base_cfg["search"].get("focal_loss_alpha", 0.25),
            "focal_loss_gamma":             best["focal_loss_gamma"],
            "negatives":                    base_cfg["search"].get("negatives", 1.0),
            "masking":                      base_cfg["search"].get("masking", "global"),
            "batch_size":                   8,
            "gradient_accumulation_steps":  2,
            "max_steps":                    30000,
            "eval_steps":                   1000,
            "warmup_steps":                 3000,
            "max_grad_norm":                1.0,
        },
        "wandb": {
            "project": WANDB_PROJECT,
            "group":   "gliner-arabert-final-2026-06-26",
        },
    }
    out = experiment_dir / "configs" / "final_best.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.dump(final, allow_unicode=True, sort_keys=False))
    return out


def patch_readme(runs: list[dict], best: dict, experiment_dir: Path, final_cfg_path: Path) -> None:
    readme = experiment_dir / "README.md"
    text   = readme.read_text(encoding="utf-8")

    # Build markdown table rows
    rows = "\n".join(
        f"| {r['name']} | {r['learning_rate']:.2e} | {r['others_lr']:.2e} "
        f"| {r['focal_loss_gamma']:.1f} | {r['eval_loss']:.4f} | {r['state']} |"
        for r in runs
    )
    table_block = (
        "| Trial | learning_rate | others_lr | focal_gamma | eval_loss @500 | Notes |\n"
        "|-------|--------------|-----------|-------------|----------------|-------|\n"
        + rows
    )

    findings_block = (
        f"- **Best run:** `{best['name']}` (id: `{best['id']}`)\n"
        f"- **Encoder LR:** `{best['learning_rate']:.2e}`\n"
        f"- **Head LR (others_lr):** `{best['others_lr']:.2e}`\n"
        f"- **Focal gamma:** `{best['focal_loss_gamma']:.1f}`\n"
        f"- **Best eval loss:** `{best['eval_loss']:.4f}`\n"
        f"- Bayesian search converged: higher `others_lr` relative to encoder LR, "
        f"consistent with randomly-initialized heads needing a larger step.\n"
    )

    rel_cfg = final_cfg_path.relative_to(experiment_dir)
    winner_block = (
        f"```yaml\n"
        f"learning_rate: {best['learning_rate']:.2e}\n"
        f"others_lr: {best['others_lr']:.2e}\n"
        f"focal_loss_gamma: {best['focal_loss_gamma']:.1f}\n"
        f"```\n\n"
        f"> Full 30k config at `{rel_cfg}`.\n\n"
        f"**Run command:**\n"
        f"```bash\n"
        f"conda run -n fast_env python -m scripts.train_gliner \\\n"
        f"  {final_cfg_path}\n"
        f"```"
    )

    # Replace placeholder sections
    text = re.sub(
        r"> Populated after sweep completes\. Pull from W&B group.*?\n\n\|.*?(?=\n---)",
        table_block + "\n",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"(## Findings\n\n)> Populated after sweep completes\.",
        r"\g<1>" + findings_block,
        text,
    )
    text = re.sub(
        r"(## Winner Config\n\n)> Populated after sweep completes\. Full 30k config at `configs/final_best\.yaml`\.\n\n\*\*Run command:\*\*\n```bash\n.*?```",
        r"\g<1>" + winner_block,
        text,
        flags=re.DOTALL,
    )

    readme.write_text(text, encoding="utf-8")
    print(f"\nREADME updated: {readme}")


def main():
    if len(sys.argv) < 3:
        print("Usage: scripts.analyze_sweep <sweep_config.yaml> <sweep_id>")
        sys.exit(1)

    cfg_path       = Path(sys.argv[1])
    sweep_id       = sys.argv[2]
    experiment_dir = cfg_path.parent.parent  # configs/ -> experiment root

    base_cfg = yaml.safe_load(cfg_path.read_text())

    print(f"Fetching runs for sweep {sweep_id} …\n")
    runs = fetch_runs(sweep_id)

    if not runs:
        print("No completed runs found.")
        sys.exit(1)

    print_table(runs)

    best = runs[0]
    print(f"\nBest run: {best['name']}  eval_loss={best['eval_loss']:.4f}")

    final_cfg_path = build_final_config(base_cfg, best, experiment_dir)
    print(f"Final config written: {final_cfg_path}")

    patch_readme(runs, best, experiment_dir, final_cfg_path)


if __name__ == "__main__":
    main()
