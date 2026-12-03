"""Render synthetic photos of braille MATH pages (UEB) with YOLO labels, for BrailleX Stage 1.

2D procedural renderer in OpenCV. A raised dot is only visible through its 3D shading, so each
dot is drawn as a soft shadow (away from the light) plus a highlight (towards the light).

Corruption benchmark design
---------------------------
Every page is described once (layout, lighting, camera) from a per-page seed. The SAME page is
then rendered under each condition; only the corruption differs. So a drop in accuracy between
`test_clean` and `test_ghost` is caused by ghost dots alone.

Conditions and label policy (labels = what the student actually wrote):
  clean       no corruption
  faint       ~40% of dots pressed weakly            -> still labelled (they are real dots)
  erased      half-flattened traces of erased dots   -> NOT labelled (student removed them);
              a few whole cells erased               -> those cells removed from labels
  ghost       dents from braille on the back side    -> NOT labelled; shaded the opposite way
  misaligned  rows shifted / cells jittered (page reinserted, uneven spacing) -> labelled where they are
  flat_light  light from the front: little shadow, low contrast (the real failure on Angelina's test set)

Output (YOLO layout):
  <out>/images/<split>/<page>.jpg, <out>/labels/<split>/<page>.txt, <out>/pages/<split>/<page>.json
  splits: train, val (clean only), test_<condition> for each condition
  <page>.json holds the ground-truth braille string and LaTeX for every line (for end-to-end tests).

Usage:
    python stage1/render_synthetic.py --out datasets/synth --train 300 --val 50 --test 60
"""
import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

W, H = 1024, 1376  # same size as Angelina photos
CONDITIONS = ["clean", "faint", "erased", "ghost", "misaligned", "flat_light"]
DOT_OFFSETS = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]  # dots 1..6 as (col, row)


# ---------------------------------------------------------------- page description
def load_expressions(pairs_path):
    by_split = {"train": [], "val": [], "test": []}
    for line in open(pairs_path, encoding="utf-8"):
        r = json.loads(line)
        by_split[r["split"]].append((r["braille"], r["latex"]))
    return by_split


def describe_page(seed, exprs):
    """Everything about a page except the corruption."""
    r = random.Random(seed)
    p = r.uniform(8.0, 11.0)                    # dot pitch in px (2.5 mm in real braille)
    page = {
        "seed": seed,
        "pitch": p,
        "cell_pitch": p * r.uniform(2.3, 2.5),  # 6 mm
        "line_pitch": p * r.uniform(3.8, 4.4),  # 10 mm
        "radius": p * r.uniform(0.26, 0.34),
        "margin_x": r.uniform(40, 90),
        "margin_y": r.uniform(50, 110),
        "paper": r.uniform(0.72, 0.92),
        "tint": [r.uniform(0.93, 1.0), r.uniform(0.95, 1.0), r.uniform(0.95, 1.0)],
        "light_angle": r.uniform(-math.pi * 0.85, -math.pi * 0.15),  # light from the top half
        "relief": r.uniform(0.8, 1.2),
        "gradient": (r.uniform(-0.12, 0.12), r.uniform(-0.12, 0.12)),
        "rotation": r.uniform(-3, 3),
        "persp": r.uniform(0.0, 0.03),
        "blur": r.uniform(0.0, 1.0),
        "noise": r.uniform(0.005, 0.03),
        "jpeg": r.randint(60, 95),
    }
    # layout: fill lines with expressions, 3 blank cells between expressions on a line
    cells_per_line = int((W - 2 * page["margin_x"]) / page["cell_pitch"])
    n_lines = int((H - 2 * page["margin_y"] - 2 * p) / page["line_pitch"])
    lines, cur, cur_latex = [], "", []
    while len(lines) < n_lines:
        b, lx = r.choice(exprs)
        if len(b) > cells_per_line:
            continue
        sep = "⠀⠀⠀" if cur else ""
        if len(cur) + len(sep) + len(b) <= cells_per_line and r.random() < 0.6:
            cur, cur_latex = cur + sep + b, cur_latex + [lx]
        else:
            if cur:
                lines.append({"braille": cur, "latex": cur_latex})
            if r.random() < 0.1 and len(lines) < n_lines:
                lines.append({"braille": "", "latex": []})  # blank line
            cur, cur_latex = b, [lx]
    page["lines"] = lines[:n_lines]
    # per-dot pressure jitter, fixed per page so every condition shares it
    page["pressure"] = [[[r.uniform(0.8, 1.1) for _ in range(6)] for _ in ln["braille"]] for ln in page["lines"]]
    return page


def cell_positions(page, r_cor=None, misaligned=False):
    """(x of dot 1, y of dot 1, mask, line index, cell index) for every non-blank cell."""
    out = []
    shift = 0.0
    for li, ln in enumerate(page["lines"]):
        y = page["margin_y"] + li * page["line_pitch"]
        slant = 0.0
        if misaligned:
            if r_cor.random() < 0.15:                      # page taken out and put back
                shift += r_cor.uniform(-0.6, 0.6) * page["pitch"]
            slant = r_cor.uniform(-0.012, 0.012)
        for ci, ch in enumerate(ln["braille"]):
            mask = ord(ch) - 0x2800
            x = page["margin_x"] + ci * page["cell_pitch"]
            dx = dy = 0.0
            if misaligned:
                dx = r_cor.gauss(0, 0.18) * page["pitch"]
                dy = r_cor.gauss(0, 0.12) * page["pitch"]
            if mask:
                out.append([x + dx, y + shift + dy + slant * (x - page["margin_x"]), mask, li, ci])
    return out


# ---------------------------------------------------------------- rendering
def stamp(layers, x, y, rad, strength, light, inverted=False, flatten=1.0):
    """Add one dot's shadow and highlight to the (shadow, highlight) layers."""
    sh, hl = layers
    lx, ly = light
    if inverted:  # a dent: lit on the far side, shadow on the near side
        lx, ly = -lx, -ly
    s = 16  # sub-pixel precision for cv2.circle
    def circ(img, cx, cy, rr, v):
        cv2.circle(img, (int(cx * s), int(cy * s)), max(1, int(rr * s)), v, -1, cv2.LINE_AA, shift=4)
    rr = rad * flatten
    circ(sh, x - lx * rr * 0.6, y - ly * rr * 0.6, rr * 1.1, strength)
    circ(hl, x + lx * rr * 0.35, y + ly * rr * 0.35, rr * 0.6, strength)


def render(page, condition, cond_seed):
    r_cor = random.Random(cond_seed)
    p, rad = page["pitch"], page["radius"]
    relief = page["relief"] * (0.3 if condition == "flat_light" else 1.0)
    a = page["light_angle"]
    light = (math.cos(a), math.sin(a))
    if condition == "flat_light":  # light almost from the camera: shading barely directional
        light = (light[0] * 0.3, light[1] * 0.3)

    sh = np.zeros((H, W), np.float32)
    hl = np.zeros((H, W), np.float32)
    cells = cell_positions(page, r_cor, misaligned=(condition == "misaligned"))
    labels = []

    for x, y, mask, li, ci in cells:
        pressure = page["pressure"][li][ci]
        if condition == "erased" and r_cor.random() < 0.05:
            # whole cell erased: only flattened traces remain, no label
            for d in range(6):
                if mask >> d & 1:
                    ox, oy = DOT_OFFSETS[d]
                    stamp((sh, hl), x + ox * p, y + oy * p, rad, r_cor.uniform(0.2, 0.35), light, flatten=1.3)
            continue
        for d in range(6):
            ox, oy = DOT_OFFSETS[d]
            if mask >> d & 1:
                st = pressure[d]
                if condition == "faint" and r_cor.random() < 0.4:
                    st *= r_cor.uniform(0.2, 0.4)
                stamp((sh, hl), x + ox * p, y + oy * p, rad, st, light)
            elif condition == "erased" and r_cor.random() < 0.12:
                # trace of a dot the student erased (eraser rarely flattens fully)
                stamp((sh, hl), x + ox * p, y + oy * p, rad, r_cor.uniform(0.2, 0.4), light, flatten=1.3)
        m = rad + 0.25 * p  # box covers the 2x3 dot area plus a margin, like Angelina
        labels.append((mask - 1, x - m, y - m, x + p + m, y + 2 * p + m))

    if condition == "ghost":
        # braille on the back side: mirrored, offset by about half a line, pressed in
        back = describe_page(cond_seed, [(ln["braille"], None) for ln in page["lines"] if ln["braille"]] or [("⠿", None)])
        back.update({k: page[k] for k in ("pitch", "cell_pitch", "line_pitch", "radius", "margin_x")})
        off_y = page["line_pitch"] * r_cor.uniform(0.35, 0.65)
        off_x = r_cor.uniform(-0.5, 0.5) * page["cell_pitch"]
        for x, y, mask, _, _ in cell_positions(back):
            for d in range(6):
                if mask >> d & 1:
                    ox, oy = DOT_OFFSETS[d]
                    xm = W - (x + ox * p) + off_x  # mirrored horizontally
                    stamp((sh, hl), xm, y + oy * p + off_y, rad, r_cor.uniform(0.5, 0.8), light, inverted=True)

    # soften into shading, then compose onto paper
    k = max(0.6, rad * 0.45)
    sh = cv2.GaussianBlur(sh, (0, 0), k)
    hl = cv2.GaussianBlur(hl, (0, 0), k * 0.7)
    r_ph = random.Random(page["seed"] * 7 + 1)  # photo randomness shared by all conditions
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = page["gradient"]
    paper = page["paper"] + gx * (xx / W - 0.5) + gy * (yy / H - 0.5)
    tex = cv2.GaussianBlur(np.random.default_rng(page["seed"]).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.5)
    paper = paper + tex * 0.02
    img = paper - 0.22 * relief * sh + 0.30 * relief * hl
    if condition == "flat_light":
        img = page["paper"] + (img - page["paper"]) * 0.8 + 0.04  # washed out
    img = np.clip(img, 0, 1)
    img = np.stack([img * t for t in page["tint"]], -1)

    # camera: rotation + slight perspective (applied to labels too)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    j = page["persp"] * W
    dst = src + np.float32([[r_ph.uniform(-j, j), r_ph.uniform(-j, j)] for _ in range(4)])
    Hm = cv2.getPerspectiveTransform(src, dst)
    R = np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), page["rotation"], 1.0), [0, 0, 1]])
    M = (R @ Hm).astype(np.float64)
    img = cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(0.25, 0.22, 0.2))
    if page["blur"] > 0.2:
        img = cv2.GaussianBlur(img, (0, 0), page["blur"])
    img = img + np.random.default_rng(page["seed"] + 1).normal(0, page["noise"], img.shape).astype(np.float32)
    img8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)

    yolo = []
    for c, x1, y1, x2, y2 in labels:
        pts = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), M)[0]
        bx1, by1 = np.clip(pts.min(0), 0, [W, H])
        bx2, by2 = np.clip(pts.max(0), 0, [W, H])
        if bx2 - bx1 > 3 and by2 - by1 > 3:
            yolo.append(f"{c} {(bx1 + bx2) / 2 / W:.6f} {(by1 + by2) / 2 / H:.6f} {(bx2 - bx1) / W:.6f} {(by2 - by1) / H:.6f}")
    return img8, yolo


def write(out, split, name, img, yolo, page, condition):
    for sub in ("images", "labels", "pages"):
        (out / sub / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, page["jpeg"]])
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(yolo) + ("\n" if yolo else ""))
    meta = {"page": name, "condition": condition, "seed": page["seed"],
            "lines": [ln for ln in page["lines"]]}
    (out / "pages" / split / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/ueb_pairs.jsonl")
    ap.add_argument("--out", default="datasets/synth")
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--val", type=int, default=50)
    ap.add_argument("--test", type=int, default=60, help="pages per test condition")
    ap.add_argument("--train-conditions", default="clean",
                    help="comma list; e.g. clean,ghost to add a corruption to training (round 2)")
    ap.add_argument("--only", default=None, help="render only this split prefix (train/val/test)")
    args = ap.parse_args()

    out = Path(args.out)
    exprs = load_expressions(args.pairs)
    train_conds = args.train_conditions.split(",")

    jobs = []
    if args.only in (None, "train"):
        jobs += [("train", 100_000 + i, train_conds[i % len(train_conds)], "train") for i in range(args.train)]
    if args.only in (None, "val"):
        jobs += [("val", 200_000 + i, "clean", "val") for i in range(args.val)]
    if args.only in (None, "test"):
        jobs += [(f"test_{c}", 300_000 + i, c, "test") for c in CONDITIONS for i in range(args.test)]

    for n, (split, seed, cond, expr_split) in enumerate(jobs):
        page = describe_page(seed, exprs[expr_split])
        img, yolo = render(page, cond, seed * 31 + CONDITIONS.index(cond))
        write(out, split, f"p{seed}" + ("" if split.startswith("test") else f"_{cond}"), img, yolo, page, cond)
        if n % 50 == 0:
            print(f"{n}/{len(jobs)} {split}", flush=True)

    names = "\n".join(f"  {i}: d{''.join(str(b + 1) for b in range(6) if (i + 1) >> b & 1)}" for i in range(63))
    (out / "synth.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnc: 63\nnames:\n{names}\n")
    print("done:", out.resolve())


if __name__ == "__main__":
    main()
