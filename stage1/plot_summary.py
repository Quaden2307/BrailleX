"""Summary graphs for the synthetic-only Stage 1 experiment (trained only on OpenCV pages, from COCO weights).

1. rounds.png       corruption benchmark per training round (synthetic test pages)
2. sim_to_real.png  synthetic test pages vs real photos (Angelina) vs real scans (DSBI)

    python stage1/plot_summary.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs" / "stage1"
CONDS = ["clean", "faint", "erased", "ghost", "misaligned", "flat_light"]
LAB = {"clean": "Clean", "faint": "Faint dots", "erased": "Erasure traces", "ghost": "Ghost dots",
       "misaligned": "Misaligned", "flat_light": "Flat lighting"}
COLS = ["#9aa5b1", "#2a6fdb", "#2f9e6e", "#d9822b"]


def style(ax, ylabel):
    ax.set_ylim(0, 122)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


synth = json.load(open(R / "benchmark_synthonly" / "results.json"))
real = json.load(open(R / "real_test_synthonly.json"))

# 1) rounds
fig, ax = plt.subplots(figsize=(11, 4.5))
x, n = np.arange(len(CONDS)), len(synth)
for i, (name, res) in enumerate(synth.items()):
    b = ax.bar(x + (i - (n - 1) / 2) * 0.8 / n, [res[c]["cell_accuracy"] * 100 for c in CONDS], 0.8 / n,
               label=name, color=COLS[i])
    ax.bar_label(b, fmt="%.0f", fontsize=8, padding=2)
ax.set_xticks(x, [LAB[c] for c in CONDS])
style(ax, "Cells read correctly (%)")
f1, f2 = synth["Round 1: clean only"]["flat_light"]["cell_accuracy"], synth["Round 2: + flat lighting"]["flat_light"]["cell_accuracy"]
ax.set_title(f"Synthetic-only training, worst corruption first: flat lighting {f1:.0%} -> {f2:.0%}")
ax.legend(frameon=False, loc="upper center", ncol=3)
fig.tight_layout()
fig.savefig(R / "rounds.png", dpi=150)

# 2) sim-to-real
names = list(synth)
fig, ax = plt.subplots(figsize=(11, 4.5))
x = np.arange(len(names))
series = [("Synthetic math pages (60, held out)", [synth[k]["clean"]["cell_accuracy"] for k in names]),
          ("Real photos: Angelina (284)", [real[k]["angelina_photos"]["cell_accuracy"] for k in names]),
          ("Real scans: DSBI (110)", [real[k]["dsbi_scans"]["cell_accuracy"] for k in names])]
for i, (lab, vals) in enumerate(series):
    b = ax.bar(x + (i - 1) * 0.27, [v * 100 for v in vals], 0.27, label=lab, color=COLS[i + 1])
    ax.bar_label(b, fmt="%.0f", fontsize=9, padding=2)
ax.set_xticks(x, names)
style(ax, "Cells read correctly (%)")
ax.set_title("Sim-to-real gap: trained only on synthetic pages, tested on real braille never seen in training")
ax.legend(frameon=False, loc="upper center", ncol=3)
fig.tight_layout()
fig.savefig(R / "sim_to_real.png", dpi=150)
print("saved", R / "rounds.png", "and", R / "sim_to_real.png")
