"""Train the BrailleX Stage 1 cell detector (YOLO nano) on Angelina.

Experiment: COCO-pretrained vs random init, identical data/settings/epochs.
    python stage1/train_yolo.py --init pretrained --epochs 50
    python stage1/train_yolo.py --init scratch    --epochs 50

Quick local smoke test (Mac):
    python stage1/train_yolo.py --init pretrained --epochs 2 --fraction 0.25 --name smoke
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

# Absolute path: Ultralytics nests *relative* project paths under its global runs_dir setting,
# which may point at a different project on your machine.
RUNS = Path(__file__).resolve().parents[1] / "runs" / "stage1"


def pick_device():
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    ap.add_argument("--arch", default="yolov8n", help="yolov8n (plan), or e.g. yolo11n")
    ap.add_argument("--data", default="datasets/angelina_yolo/braille.yaml")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1024, help="Angelina pages are ~1024x1376; a cell is ~23 px at 1024")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of train set (smoke tests)")
    ap.add_argument("--time", type=float, default=None, help="hard training budget in hours (overrides epochs)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--weights", default=None, help="start from this .pt instead of COCO/random")
    ap.add_argument("--no-test", action="store_true", help="skip the Angelina test-split eval at the end")
    args = ap.parse_args()

    # .pt = COCO-pretrained weights; .yaml = same architecture, random init
    name = args.name or f"{args.arch}_{args.init}"
    if args.weights:  # continue from our own checkpoint (e.g. the Angelina-trained model)
        model = YOLO(args.weights)
    else:
        model = YOLO(f"{args.arch}.pt" if args.init == "pretrained" else f"{args.arch}.yaml")

    model.train(
        data=args.data,
        epochs=args.epochs,
        time=args.time,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        device=args.device or pick_device(),
        project=str(RUNS),
        name=name,
        exist_ok=True,
        seed=0,
        deterministic=False,
        # --- braille-specific augmentation ---
        fliplr=0.0,     # a mirrored cell is a DIFFERENT character (dots 1-2-3 <-> 4-5-6)
        flipud=0.0,     # same for vertical flips
        degrees=5.0,    # small rotations only; photos are roughly upright
        perspective=0.0005,
        scale=0.3,      # default 0.5 can shrink ~23px cells to unreadable
        mosaic=1.0,     # fine: tiles keep orientation
        hsv_v=0.5,      # lighting varies a lot; dots are only visible via shadows
        # --- dense pages ---
        max_det=1500,   # up to ~620 cells per page; default 300 would silently cut off
        plots=True,
    )

    if args.no_test:
        return
    # Report on Angelina's held-out real-user test set (never used for training or model selection)
    best = YOLO(str(RUNS / name / "weights" / "best.pt"))
    m = best.val(data=args.data, split="test", imgsz=args.imgsz, max_det=1500,
                 device=args.device or pick_device(), project=str(RUNS),
                 name=f"{name}_test", exist_ok=True)
    print(f"TEST  precision={m.box.mp:.3f}  recall={m.box.mr:.3f}  mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")


if __name__ == "__main__":
    main()
