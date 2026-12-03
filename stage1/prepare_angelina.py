"""Convert the Angelina Braille dataset to YOLO format for BrailleX Stage 1.

Angelina CSV row:  left;top;right;bottom;label   (coords are fractions 0..1, label 1..63 = dot bitmask)
YOLO label row:    class cx cy w h               (fractions 0..1, class 0..62 = label - 1)

Splits follow Angelina's own lists (split by page, never by photo):
  train = books/train + handwritten/train + not_braille/train (negatives, empty labels)
  val   = books/val + handwritten/val
  test  = uploaded/test  (real user uploads; the held-out set we report)

Images are symlinked, not copied.

Usage:
    git clone --depth 1 https://github.com/IlyaOvodov/AngelinaDataset external/AngelinaDataset
    python stage1/prepare_angelina.py --src external/AngelinaDataset --out datasets/angelina_yolo
"""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path

SPLITS = {
    "train": ["books/train.txt", "handwritten/train.txt", "not_braille/train.txt"],
    "val": ["books/val.txt", "handwritten/val.txt"],
    "test": ["uploaded/test.txt"],
}


def dots(label):
    """63 -> '123456', 9 -> '14' (for class names)."""
    return "".join(str(i + 1) for i in range(6) if label >> i & 1)


def convert_csv(csv_path):
    rows = []
    if not csv_path.exists():
        return rows  # negative example: no braille on the page
    with open(csv_path, newline="") as f:
        for rec in csv.reader(f, delimiter=";"):
            if len(rec) < 5:
                continue
            l, t, r, b = (min(max(float(v), 0.0), 1.0) for v in rec[:4])
            label = int(rec[4])
            if not 1 <= label <= 63 or r <= l or b <= t:
                continue
            rows.append((label - 1, (l + r) / 2, (t + b) / 2, r - l, b - t))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="external/AngelinaDataset")
    ap.add_argument("--out", default="datasets/angelina_yolo")
    args = ap.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out).resolve()

    class_counts = Counter()
    for split, lists in SPLITS.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_img = n_box = n_missing = 0
        for list_file in lists:
            group_dir = (src / list_file).parent
            for line in (src / list_file).read_text().splitlines():
                rel = line.strip().replace("\\", "/")  # lists use Windows separators
                if not rel:
                    continue
                img = group_dir / rel
                if not img.exists():
                    n_missing += 1
                    continue
                # unique, flat name: group__subdir__file.jpg
                stem = "__".join(img.relative_to(src).with_suffix("").parts).replace(".labeled", "")
                dst_img = out / "images" / split / f"{stem}{img.suffix.lower()}"
                if dst_img.is_symlink() or dst_img.exists():
                    dst_img.unlink()
                os.symlink(img, dst_img)
                rows = convert_csv(img.with_suffix(".csv"))
                with open(out / "labels" / split / f"{stem}.txt", "w") as f:
                    for c, cx, cy, w, h in rows:
                        f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                        if split == "train":
                            class_counts[c] += 1
                n_img += 1
                n_box += len(rows)
        print(f"{split:5}: {n_img} images, {n_box} cells" + (f", {n_missing} listed but missing" if n_missing else ""))

    names = "\n".join(f"  {i}: d{dots(i + 1)}" for i in range(63))
    (out / "braille.yaml").write_text(
        f"# Angelina in YOLO format. Class i = braille cell with dot bitmask i+1 (Unicode U+2800 + i + 1).\n"
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 63\nnames:\n{names}\n"
    )
    print(f"wrote {out / 'braille.yaml'}")
    print(f"classes seen in train: {len(class_counts)}/63; rarest: "
          + ", ".join(f"d{dots(c + 1)}={n}" for c, n in sorted(class_counts.items(), key=lambda kv: kv[1])[:5]))


if __name__ == "__main__":
    main()
