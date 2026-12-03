"""Score every Stage 1 model on Angelina's 50 real user-uploaded photos (the sim-to-real check)."""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cells import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"Angelina only": "yolov8n_pretrained", "Synthetic clean only": "synth_clean_baseline",
          "Round 2: + flat": "synth_r2_plus_flat", "Round 3: + flat + faint": "synth_r3_plus_flat_faint",
          "Mixed: synthetic + Angelina": "mixed_synth_r3_angelina"}
out = {}
for name, run in MODELS.items():
    r = evaluate(YOLO(str(ROOT / "runs/stage1" / run / "weights/best.pt")), ROOT / "datasets/angelina_yolo", "test")
    out[name] = r
    print(f"REAL TEST {name:30} cell acc {r['cell_accuracy']:.3f}  found {r['found']:.3f}  precision {r['precision']:.3f}")
json.dump(out, open(ROOT / "runs/stage1/real_test_results.json", "w"), indent=1)
