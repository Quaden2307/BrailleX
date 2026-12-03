"""Score Stage 1 models on REAL braille images only (none of these are used for training).

Real test sets:
  angelina_photos   all 284 labelled Angelina braille photos (books + handwritten + user uploads; Russian
                    literary text, phone photos). The 44 non-braille photos are scored separately
                    as false alarms.
  dsbi_scans        all 110 DSBI pages with front-side braille (Chinese, 200 dpi flatbed scans,
                    double-sided: back-side dents are present and unlabelled)

    python stage1/eval_real.py --model "Synthetic clean=runs/stage1/synthonly_r1_clean/weights/best.pt" ...
"""
import argparse
import json
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cells import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def combine(parts):
    """Pool per-split results weighted by cell counts."""
    cells = sum(p["cells"] for p in parts)
    found = sum(p["found"] * p["cells"] for p in parts)
    right = sum(p["cell_accuracy"] * p["cells"] for p in parts)
    return {"images": sum(p["images"] for p in parts), "cells": cells,
            "found": found / cells, "cell_accuracy": right / cells}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help='"Name=path/to/best.pt"')
    ap.add_argument("--angelina", default=str(ROOT / "datasets/angelina_yolo"))
    ap.add_argument("--dsbi", default=str(ROOT / "datasets/dsbi_yolo"))
    ap.add_argument("--out", default=str(ROOT / "runs/stage1/real_test_results.json"))
    args = ap.parse_args()

    results = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        model = YOLO(path)
        ang = [evaluate(model, args.angelina, s) for s in ("train", "val", "test")]
        # negatives (not_braille) live in angelina train; their wrong boxes are in the train split's precision
        dsbi = evaluate(model, args.dsbi, "all")
        results[name] = {"angelina_photos": combine(ang), "angelina_by_split": ang, "dsbi_scans": dsbi}
        a = results[name]["angelina_photos"]
        print(f"REAL {name:32} Angelina photos: cell acc {a['cell_accuracy']:.3f} found {a['found']:.3f} | "
              f"DSBI scans: cell acc {dsbi['cell_accuracy']:.3f} found {dsbi['found']:.3f} precision {dsbi['precision']:.3f}",
              flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
