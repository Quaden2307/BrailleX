"""Overlay validation curves of the pretrained and from-scratch runs (the Stage 1 experiment graph)."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

RUNS = Path(__file__).resolve().parents[1] / "runs" / "stage1"
SERIES = {"COCO-pretrained (yolov8n.pt)": ("yolov8n_pretrained", "#2a6fdb"),
          "Random init (yolov8n.yaml)": ("yolov8n_scratch", "#d9822b")}
METRICS = [("metrics/mAP50(B)", "Validation mAP@50"), ("metrics/recall(B)", "Validation recall"),
           ("val/cls_loss", "Validation classification loss")]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for label, (run, color) in SERIES.items():
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(RUNS / run / "results.csv"))]
    ep = [int(r["epoch"]) for r in rows]
    for ax, (key, title) in zip(axes, METRICS):
        ax.plot(ep, [float(r[key]) for r in rows], color=color, lw=2, label=label)
for ax, (_, title) in zip(axes, METRICS):
    ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False)
fig.suptitle("Stage 1: same data, settings and 50 epochs; only the starting weights differ (Angelina, 191 pages)")
fig.tight_layout()
out = RUNS / "pretrained_vs_scratch.png"
fig.savefig(out, dpi=150)
print(out)
