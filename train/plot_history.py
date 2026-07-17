"""
Plot training curves (loss, respiratory Se/Sp/Score, cardiac accuracy) from
either the in-progress log file (logs/train.log) or the final structured
history (logs/train_history.json) once training completes.

Usage:
    python train/plot_history.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "preprocess"))
import run_utils  # noqa: E402

EPOCH_LINE_RE = re.compile(
    r"\[epoch (\d+)/(\d+)\] resp_loss=([\d.]+) card_loss=([\d.]+) \| "
    r"resp Se=([\d.]+) Sp=([\d.]+) Score=([\d.]+) \| card acc=([\d.]+) \| \(([\d.]+)s\)"
)


def parse_log(log_path):
    rows = []
    with open(log_path) as f:
        for line in f:
            m = EPOCH_LINE_RE.search(line)
            if not m:
                continue
            rows.append({
                "epoch": int(m.group(1)),
                "resp_loss": float(m.group(3)),
                "card_loss": float(m.group(4)),
                "resp_se": float(m.group(5)),
                "resp_sp": float(m.group(6)),
                "resp_score": float(m.group(7)),
                "card_acc": float(m.group(8)),
                "elapsed_s": float(m.group(9)),
            })
    return rows


def parse_history_json(history_path):
    with open(history_path) as f:
        data = json.load(f)
    rows = []
    for h in data["history"]:
        rows.append({
            "epoch": h["epoch"],
            "resp_loss": h["resp_loss"],
            "card_loss": h["card_loss"],
            "resp_se": h["resp_metrics"]["sensitivity"],
            "resp_sp": h["resp_metrics"]["specificity"],
            "resp_score": h["resp_metrics"]["score"],
            "card_acc": h["cardiac_metrics"]["accuracy"],
            "elapsed_s": h["elapsed_s"],
        })
    return rows


def load_rows(run_dir):
    history_path = run_dir / "train_history.json"
    log_path = run_dir / "train.log"
    if history_path.exists():
        print(f"Using structured history: {history_path}")
        return parse_history_json(history_path)
    if log_path.exists():
        print(f"Training not finished yet -- parsing in-progress log: {log_path}")
        return parse_log(log_path)
    print(f"No train.log or train_history.json found in {run_dir}.")
    sys.exit(1)


def main():
    run_dir = run_utils.find_latest_run_dir(REPO_ROOT / "logs", "train")
    if run_dir is None:
        print("No logs/train_*/ run folder found. Run train/train.py first.")
        sys.exit(1)
    print(f"Using latest train run: {run_dir}")
    rows = load_rows(run_dir)
    if not rows:
        print("No completed epochs found yet in the log -- nothing to plot.")
        sys.exit(0)

    epochs = [r["epoch"] for r in rows]

    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

    ax = axes[0]
    ax.plot(epochs, [r["resp_loss"] for r in rows], marker="o", label="respiratory loss")
    ax.plot(epochs, [r["card_loss"] for r in rows], marker="o", label="cardiac loss")
    ax.set_ylabel("training loss")
    ax.set_title("Training loss per epoch")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(epochs, [r["resp_se"] for r in rows], marker="o", label="Sensitivity (Se)")
    ax.plot(epochs, [r["resp_sp"] for r in rows], marker="o", label="Specificity (Sp)")
    ax.plot(epochs, [r["resp_score"] for r in rows], marker="o", linewidth=2, label="Score = (Se+Sp)/2")
    ax.set_ylabel("respiratory metric")
    ax.set_ylim(0, 1)
    ax.set_title("Respiratory head (ICBHI test set)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(epochs, [r["card_acc"] for r in rows], marker="o", color="tab:green", label="accuracy")
    ax.set_ylabel("cardiac accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1)
    ax.set_title("Cardiac head (CinC 2016 test set)")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = run_dir / "training_curves.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved {out_path}")

    best = max(rows, key=lambda r: (r["resp_score"] + r["card_acc"]) / 2)
    print(f"\nBest epoch so far: {best['epoch']} "
          f"(resp Score={best['resp_score']:.3f}, card acc={best['card_acc']:.3f})")
    print(f"Latest epoch: {rows[-1]['epoch']} "
          f"(resp Score={rows[-1]['resp_score']:.3f}, card acc={rows[-1]['card_acc']:.3f})")


if __name__ == "__main__":
    main()
