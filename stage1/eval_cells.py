"""Per-cell metrics (the ones that matter for reading): did we find the cell, and are its dots right?

    python stage1/eval_cells.py --weights runs/stage1/yolov8n_pretrained/weights/best.pt --split test
"""
import argparse
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def evaluate(model, data_dir, split, imgsz=1024, conf=0.25):
    """Returns per-cell metrics for one split folder of a YOLO-layout dataset."""
    imgs = sorted((Path(data_dir) / "images" / split).iterdir())
    n_gt = n_pred = n_found = n_right = 0
    per_dot_err = np.zeros(6, int)
    for img in imgs:
        res = model.predict(str(img), imgsz=imgsz, conf=conf, max_det=1500, verbose=False)[0]
        H, W = res.orig_shape
        pb, pc = res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int) + 1
        lab = np.loadtxt(Path(data_dir) / "labels" / split / f"{img.stem}.txt", ndmin=2)
        n_pred += len(pb)
        if lab.size == 0:
            continue
        gc = lab[:, 0].astype(int) + 1
        cx, cy, w, h = lab[:, 1] * W, lab[:, 2] * H, lab[:, 3] * W, lab[:, 4] * H
        gb = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        n_gt += len(gb)
        if len(pb):
            m = iou(gb, pb)
            best = m.argmax(1)
            hit = m[np.arange(len(gb)), best] >= 0.5
            n_found += hit.sum()
            n_right += (pc[best[hit]] == gc[hit]).sum()
            wrong = pc[best[hit]] ^ gc[hit]
            per_dot_err += [(wrong >> i & 1).sum() for i in range(6)]
    return {
        "split": split, "images": len(imgs), "cells": int(n_gt),
        "found": n_found / max(n_gt, 1),                # detection recall, IoU >= 0.5
        "precision": n_found / max(n_pred, 1),          # class-agnostic; extra boxes (e.g. on ghost dots) lower it
        "dots_right_given_found": n_right / max(n_found, 1),
        "cell_accuracy": n_right / max(n_gt, 1),        # found AND all six dots right
        "dot_errors_by_position": per_dot_err.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="datasets/angelina_yolo")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    args = ap.parse_args()
    r = evaluate(YOLO(args.weights), args.data, args.split, args.imgsz, args.conf)
    print(f"{r['split']}: {r['images']} images, {r['cells']} cells")
    print(f"  cell found (detection recall, IoU>=0.5): {r['found']:.3f}")
    print(f"  detection precision (class-agnostic):    {r['precision']:.3f}")
    print(f"  dots right | found:                      {r['dots_right_given_found']:.3f}")
    print(f"  cell read correctly (found AND right):   {r['cell_accuracy']:.3f}")
    print(f"  dot errors by position 1-6:              {r['dot_errors_by_position']}")


if __name__ == "__main__":
    main()
