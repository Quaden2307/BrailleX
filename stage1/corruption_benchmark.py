"""Corruption benchmark: test one model on the same synthetic pages under each corruption.

Because every test page is rendered identically except for the corruption, the drop from
`clean` to each condition measures what that corruption alone costs. The biggest drop is the
one to add to training first.

    python stage1/corruption_benchmark.py \
        --model "Angelina only=runs/stage1/yolov8n_pretrained/weights/best.pt" \
        --model "Synthetic clean baseline=runs/stage1/synth_clean_baseline/weights/best.pt" \
        --out runs/stage1/benchmark
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from eval_cells import evaluate

CONDITIONS = ["clean", "faint", "erased", "ghost", "misaligned", "flat_light"]
LABELS = {"clean": "Clean", "faint": "Faint dots", "erased": "Erasure traces", "ghost": "Ghost dots",
          "misaligned": "Misaligned cells", "flat_light": "Flat lighting"}
COLORS = ["#9aa5b1", "#2a6fdb", "#d9822b", "#2f9e6e"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help='"Name=path/to/best.pt" (repeatable)')
    ap.add_argument("--data", default="datasets/synth")
    ap.add_argument("--out", default="runs/stage1/benchmark")
    ap.add_argument("--metric", default="cell_accuracy", choices=["cell_accuracy", "found", "precision"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        model = YOLO(path)
        results[name] = {c: evaluate(model, args.data, f"test_{c}") for c in CONDITIONS}
        base = results[name]["clean"][args.metric]
        print(f"\n{name}")
        for c in CONDITIONS:
            r = results[name][c]
            print(f"  {LABELS[c]:17} cell acc {r['cell_accuracy']:.3f}  found {r['found']:.3f}  "
                  f"precision {r['precision']:.3f}  drop vs clean {base - r[args.metric]:+.3f}")
        ranked = sorted(CONDITIONS[1:], key=lambda c: results[name][c][args.metric])
        print("  worst first:", ", ".join(LABELS[c] for c in ranked))
    (out / "results.json").write_text(json.dumps(results, indent=1))

    # grouped bars: one group per condition, one bar per model
    fig, ax = plt.subplots(figsize=(11, 4.5))
    n = len(results)
    width = 0.8 / n
    x = np.arange(len(CONDITIONS))
    for i, (name, res) in enumerate(results.items()):
        vals = [res[c][args.metric] * 100 for c in CONDITIONS]
        bars = ax.bar(x + (i - (n - 1) / 2) * width, vals, width, label=name, color=COLORS[i % len(COLORS)])
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
    ax.set_xticks(x, [LABELS[c] for c in CONDITIONS])
    ax.set_ylabel({"cell_accuracy": "Cells read correctly (%)", "found": "Cells found (%)",
                   "precision": "Detection precision (%)"}[args.metric])
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Stage 1 corruption benchmark: same 60 synthetic math pages, one corruption at a time")
    fig.tight_layout()
    fig.savefig(out / f"benchmark_{args.metric}.png", dpi=150)
    print("\nsaved", out / f"benchmark_{args.metric}.png")


if __name__ == "__main__":
    main()
