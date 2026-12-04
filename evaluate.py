"""Score any model on any frozen test set.

python evaluate.py --stage translate --model lookup --test sample
python evaluate.py --stage vision    --model yolo   --test faint_dots
python evaluate.py --stage e2e       --model yolo+transformer --test clean

stage      model reads   scored against
translate  braille       latex
vision     image         braille
e2e        image         latex

Reads data/test/<test>.jsonl, prints n / cer / exact, appends a row to results/results.csv.
A test set that lacks the fields a stage needs is an error with a clear message, not a crash.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import braille
import metrics
import models

ROOT = Path(__file__).parent
TEST_DIR = ROOT / "data/test"
RESULTS = ROOT / "results/results.csv"
HEADER = ["timestamp", "stage", "model", "test_set", "n", "cer", "exact"]
STAGES = {"translate": ("braille", "latex"), "vision": ("image", "braille"), "e2e": ("image", "latex")}


def test_sets() -> list[str]:
    return sorted(path.stem for path in TEST_DIR.glob("*.jsonl"))


def build(stage: str, name: str):
    """The function that turns one model input (braille text or image path) into a prediction."""
    if stage == "translate":
        return models.get_translator(name).translate
    if stage == "vision":
        return models.get_reader(name).read
    reader_name, plus, translator_name = name.partition("+")
    if not plus:
        raise ValueError("for e2e, --model is reader+translator, for example yolo+transformer")
    reader, translator = models.get_reader(reader_name), models.get_translator(translator_name)
    return lambda image_path: translator.translate(reader.read(image_path))


def score(stage: str, model: str, test: str) -> tuple[int, float, float]:
    """Run one model over one test set and return (n, cer, exact). Writes nothing."""
    reads, target = STAGES[stage]
    path = TEST_DIR / f"{test}.jsonl"
    if not path.is_file():
        sys.exit(f"unknown test set {test!r}. Choose from: {', '.join(test_sets())}")
    lines = path.read_text(encoding="utf-8").splitlines()
    all_rows = [json.loads(line) for line in lines if line.strip()]
    rows = [row for row in all_rows if row.get(reads) is not None and row.get(target) is not None]
    if not rows:
        sys.exit(f"test set {test!r} has no rows with both {reads!r} and {target!r}, "
                 f"so it cannot be used for --stage {stage}")
    if len(rows) < len(all_rows):
        print(f"note: skipped {len(all_rows) - len(rows)} of {len(all_rows)} rows without {reads!r} and {target!r}")
    inputs = [row[reads] for row in rows]
    if reads == "image":
        inputs = [str(ROOT / image) for image in inputs]
        missing = [image for image in inputs if not Path(image).is_file()]
        if missing:
            sys.exit(f"image file missing: {missing[0]} ({len(missing)} of {len(inputs)} missing). "
                     "Test images are not in git: regenerate or download them (see AGENTS.md)")
    try:
        predict = build(stage, model)
    except ValueError as error:  # unknown name: the registry's message lists the choices
        sys.exit(str(error))
    except models.NOT_READY as error:
        sys.exit(f"model not ready yet: {error}")
    try:
        preds = [predict(model_input) for model_input in inputs]
    except models.NOT_READY as error:
        sys.exit(f"model not ready yet: {error}")
    norm = braille.normalize if target == "braille" else metrics.norm_latex
    preds = [norm(pred) for pred in preds]
    refs = [norm(row[target]) for row in rows]
    return len(rows), metrics.cer(preds, refs), metrics.exact(preds, refs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--model", required=True,
                        help=f"translate: {', '.join(models.TRANSLATORS)}. vision: {', '.join(models.READERS)}. "
                             "e2e: reader+translator")
    parser.add_argument("--test", required=True, help=f"one of: {', '.join(test_sets())}")
    args = parser.parse_args()

    n, cer, exact = score(args.stage, args.model, args.test)
    print(f"{args.stage} / {args.model} / {args.test}")
    print(f"n     = {n}")
    print(f"cer   = {cer:.4f}")
    print(f"exact = {exact:.2f}")

    new_file = not RESULTS.exists() or RESULTS.stat().st_size == 0
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(HEADER)
        # UTC, so rows written on different machines still sort by time in plots.py
        writer.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), args.stage, args.model, args.test,
                         n, f"{cer:.4f}", f"{exact:.4f}"])


if __name__ == "__main__":
    main()
