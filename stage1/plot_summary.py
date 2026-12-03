"""Two summary graphs for the video:
1. rounds: how adding the worst corruption to training changes each condition
2. sim-to-real: synthetic math pages vs real photos, for every model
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

rounds = json.load(open(R / "benchmark_rounds" / "results.json"))
final = json.load(open(R / "benchmark_final" / "results.json"))
real = json.load(open(R / "real_test_results.json"))

# 1) rounds
fig, ax = plt.subplots(figsize=(11, 4.5))
cols = ["#9aa5b1", "#2a6fdb", "#2f9e6e"]
x, n = np.arange(len(CONDS)), len(rounds)
for i, (name, res) in enumerate(rounds.items()):
    v = [res[c]["cell_accuracy"] * 100 for c in CONDS]
    b = ax.bar(x + (i - (n - 1) / 2) * 0.8 / n, v, 0.8 / n, label=name, color=cols[i])
    ax.bar_label(b, fmt="%.0f", fontsize=8, padding=2)
ax.set_xticks(x, [LAB[c] for c in CONDS]); ax.set_ylim(0, 122); ax.set_ylabel("Cells read correctly (%)")
ax.set_title("Fixing the worst corruption first: flat lighting 17% -> 70% after adding it to training")
ax.legend(frameon=False, loc="upper center", ncol=3); ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(R / "rounds.png", dpi=150)

# 2) sim-to-real
order = [("Angelina only", "Angelina only"), ("Synthetic clean only", "Synthetic clean only"),
         ("Synthetic +flat +faint", "Round 3: + flat + faint"), ("Mixed: synthetic + Angelina", "Mixed: synthetic + Angelina")]
fig, ax = plt.subplots(figsize=(10, 4.5))
x = np.arange(len(order))
syn = [final[k]["clean"]["cell_accuracy"] * 100 for k, _ in order]
rl = [real[k]["cell_accuracy"] * 100 for _, k in order]
b1 = ax.bar(x - 0.2, syn, 0.4, label="Synthetic UEB math pages (60, clean)", color="#2a6fdb")
b2 = ax.bar(x + 0.2, rl, 0.4, label="Real photos (Angelina user uploads, 50)", color="#d9822b")
for b in (b1, b2):
    ax.bar_label(b, fmt="%.0f", fontsize=9, padding=2)
ax.set_xticks(x, ["Angelina only", "Synthetic only", "Synthetic\n+flat +faint", "Mixed:\nsynthetic + Angelina"])
ax.set_ylim(0, 122); ax.set_ylabel("Cells read correctly (%)")
ax.set_title("Sim-to-real: synthetic-only training forgets real photos; mixing both is best on both")
ax.legend(frameon=False, loc="upper center", ncol=2); ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(R / "sim_to_real.png", dpi=150)
print("saved rounds.png and sim_to_real.png")
