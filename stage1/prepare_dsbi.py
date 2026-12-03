"""Convert DSBI (Li et al. 2018, double-sided braille scans) to YOLO format, as a REAL TEST set.

DSBI label file (<page>+recto.txt), coordinates in the de-skewed image <page>+recto.jpg:
  line 1: skew angle
  line 2: x positions of dot columns (2 per braille cell column: left dots 1-2-3, right dots 4-5-6)
  line 3: y positions of dot rows (3 per braille cell row)
  then one line per cell: row col d1 d2 d3 d4 d5 d6   (1-based row/col, dots 0/1)
Only front (recto) dots are labelled as cells; verso dots are dents from the back = real "ghost dots".

Boxes use the same convention as Angelina and our synthetic pages: the 2x3 dot area plus a margin
of ~0.55 dot pitch on each side. Class = dot bitmask - 1.

Usage:
    git clone --depth 1 https://github.com/yeluo1994/DSBI external/DSBI
    python stage1/prepare_dsbi.py --src external/DSBI --out datasets/dsbi_yolo
Writes split `all` (every page with recto braille; none of DSBI is used for training).
"""
import argparse
import os
from pathlib import Path

import cv2


def parse(label_path):
    lines = label_path.read_text().split("\n")
    if len(lines) < 3 or not lines[1].strip():
        return None
    xs = [float(v) for v in lines[1].split()]
    ys = [float(v) for v in lines[2].split()]
    cells = []
    for ln in lines[3:]:
        v = ln.split()
        if len(v) != 8:
            continue
        r, c = int(v[0]), int(v[1])
        dots = [int(d) for d in v[2:]]
        mask = sum(1 << i for i, d in enumerate(dots) if d)
        if mask == 0:
            continue
        xl, xr = xs[2 * (c - 1)], xs[2 * (c - 1) + 1]
        yt, yb = ys[3 * (r - 1)], ys[3 * (r - 1) + 2]
        cells.append((mask, xl, xr, yt, yb))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="external/DSBI")
    ap.add_argument("--out", default="datasets/dsbi_yolo")
    args = ap.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out).resolve()
    (out / "images" / "all").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "all").mkdir(parents=True, exist_ok=True)

    n_img = n_cell = n_empty = 0
    for lab in sorted((src / "data").rglob("*+recto.txt")):
        img = lab.with_suffix(".jpg")
        cells = parse(lab)
        if not cells or not img.exists():
            n_empty += 1
            continue
        H, W = cv2.imread(str(img)).shape[:2]
        name = f"{lab.parent.name}__{lab.stem.replace('+recto', '')}".replace(" ", "_").replace("+", "_")
        dst = out / "images" / "all" / f"{name}.jpg"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(img, dst)
        rows = []
        for mask, xl, xr, yt, yb in cells:
            m = 0.55 * (xr - xl)
            x1, x2 = max(xl - m, 0), min(xr + m, W)
            y1, y2 = max(yt - m, 0), min(yb + m, H)
            rows.append(f"{mask - 1} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (out / "labels" / "all" / f"{name}.txt").write_text("\n".join(rows) + "\n")
        n_img += 1
        n_cell += len(rows)
    print(f"DSBI: {n_img} pages with front-side braille, {n_cell} cells ({n_empty} pages without front labels skipped)")


if __name__ == "__main__":
    main()
