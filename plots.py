"""Turn results/results.csv into charts for the video.

- results/vision_by_error_type.png: vision stage, character accuracy per test set
  (clean, faint_dots, ghost_dots, misaligned, real), one bar per reader
- results/translator_comparison.png: translate stage, exact match per test set
  (clean, noise_*), one bar per translator

`--demo` draws both from made-up numbers into results/demo_*.png, titled "DEMO DATA".
It never touches results.csv or the real chart files.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).parent / "results"
VISION_TESTS = ["clean", "faint_dots", "ghost_dots", "misaligned", "real"]
# One colour per model on every chart. The three are checked for colour-blind safety as a set.
# shortcut: a model that is not listed here is drawn grey, add a checked colour for a fourth model.
COLORS = {"lookup": "#257de0", "transformer": "#f47230", "yolo": "#00b894"}
INK = "#222222"


def read_latest(path) -> pd.DataFrame:
    """The latest row per (stage, model, test_set), without the "sample" smoke test."""
    df = pd.read_csv(path).sort_values("timestamp", kind="stable")
    df = df.drop_duplicates(["stage", "model", "test_set"], keep="last")
    return df[df.test_set != "sample"]


def demo_rows() -> pd.DataFrame:
    """Made-up numbers, only for checking the chart layout."""
    rows = [("vision", "yolo", test, 200, cer, 0.0)
            for test, cer in zip(VISION_TESTS, [0.0, 0.14, 0.22, 0.09, 0.31])]
    made_up = {"lookup": [0.41, 0.33, 0.24, 0.12], "transformer": [1.0, 0.86, 0.71, 0.48]}
    rows += [("translate", model, test, 500, 0.0, exact)
             for model, values in made_up.items()
             for test, exact in zip(["clean", "noise_05", "noise_10", "noise_20"], values)]
    return pd.DataFrame(rows, columns=["stage", "model", "test_set", "n", "cer", "exact"])


def bar_chart(df: pd.DataFrame, tests: list[str], value: str, ylabel: str, title: str, out: Path):
    """Grouped bars: x = test set in the given order, one bar per model, y = df[value] from 0 to 1."""
    df = df[df.test_set.isin(tests)]
    if df.empty:
        print(f"skipped {out.name}: no results for it yet")
        return
    tests = [test for test in tests if test in set(df.test_set)]
    names = sorted(df.model.unique())
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    for i, model in enumerate(names):
        rows = df[df.model == model].set_index("test_set")
        xs = [x for x, test in enumerate(tests) if test in rows.index]
        bars = ax.bar([x + (i - (len(names) - 1) / 2) * width for x in xs],
                      [rows.loc[tests[x], value] for x in xs],
                      width, label=model, color=COLORS.get(model, "#888888"), edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, fmt="%.2f", padding=2, color=INK, fontsize=9)
    counts = ["/".join(str(n) for n in sorted(set(df[df.test_set == test].n))) for test in tests]
    ax.set_xticks(range(len(tests)), [f"{test}\nn={n}" for test, n in zip(tests, counts)])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Test set", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, color=INK, pad=18)  # room for the value label on a bar at 1.00
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Model", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="made-up numbers into results/demo_*.png")
    demo = parser.parse_args().demo

    csv_path = RESULTS / "results.csv"
    if demo:
        df = demo_rows()
    elif csv_path.is_file() and csv_path.stat().st_size:
        df = read_latest(csv_path)
    else:
        sys.exit("no results in results/results.csv yet. Run evaluate.py first")
    df = df.assign(char_accuracy=(1 - df.cer).clip(lower=0))
    prefix, tag = ("demo_", "DEMO DATA: ") if demo else ("", "")

    bar_chart(df[df.stage == "vision"], VISION_TESTS, "char_accuracy", "Character accuracy (1 - CER)",
              tag + "Vision stage: character accuracy by page error type",
              RESULTS / f"{prefix}vision_by_error_type.png")
    translate = df[df.stage == "translate"]
    noise_tests = sorted(test for test in translate.test_set.unique() if test.startswith("noise_"))
    bar_chart(translate, ["clean", *noise_tests], "exact", "Exact match (whole expression right)",
              tag + "Translation stage: exact match on clean and noisy braille",
              RESULTS / f"{prefix}translator_comparison.png")


if __name__ == "__main__":
    main()
