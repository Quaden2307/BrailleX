#!/usr/bin/env bash
# Synthetic-only Stage 1 experiment, run on a rented GPU (Vast.ai).
# Trains ONLY on OpenCV-rendered pages, starting from COCO weights; real data (Angelina, DSBI) is test only.
# Expects /workspace/code.tgz (stage1/*.py, data/ueb_pairs.jsonl) and optionally /workspace/angelina_only.pt.
set -euo pipefail
cd /workspace && mkdir -p braillex && cd braillex
tar -xzf /workspace/code.tgz 2>/dev/null
pip install -q ultralytics==8.4.226 2>&1 | grep -vi warn | tail -1 || true
pip uninstall -y -q opencv-python 2>/dev/null || true
pip install -q --force-reinstall --no-deps opencv-python-headless 2>&1 | grep -vi warn | tail -1 || true
yolo settings runs_dir=/workspace/braillex/runs > /dev/null
mkdir -p logs external runs/stage1

# real test data, straight from GitHub
[ -d external/AngelinaDataset ] || git clone -q --depth 1 https://github.com/IlyaOvodov/AngelinaDataset external/AngelinaDataset
[ -d external/DSBI ] || git clone -q --depth 1 https://github.com/yeluo1994/DSBI external/DSBI
python stage1/prepare_angelina.py --src external/AngelinaDataset --out datasets/angelina_yolo | head -3
python stage1/prepare_dsbi.py --src external/DSBI --out datasets/dsbi_yolo

# synthetic data (deterministic: identical to the local copy)
python stage1/render_synthetic.py --out datasets/synth --train 300 --val 50 --test 60 | tail -1
for spec in "r2:clean,flat_light" "r3:clean,flat_light,faint"; do
  r=${spec%%:*}; conds=${spec#*:}
  python stage1/render_synthetic.py --out datasets/synth_$r --only train --train 300 --train-conditions $conds | tail -1
  ln -sfn /workspace/braillex/datasets/synth/images/val datasets/synth_$r/images/val
  ln -sfn /workspace/braillex/datasets/synth/labels/val datasets/synth_$r/labels/val
  sed "s#^path: .*#path: /workspace/braillex/datasets/synth_$r#" datasets/synth/synth.yaml > datasets/synth_$r/synth.yaml
done
sed -i "s#^path: .*#path: /workspace/braillex/datasets/synth#" datasets/synth/synth.yaml

# train: COCO-pretrained yolov8n, synthetic pages only, same budget for every round
EPOCHS=${EPOCHS:-50}
for spec in "synthonly_r1_clean:synth" "synthonly_r2_flat:synth_r2" "synthonly_r3_flat_faint:synth_r3"; do
  name=${spec%%:*}; data=${spec#*:}
  python stage1/train_yolo.py --init pretrained --data datasets/$data/synth.yaml --epochs $EPOCHS --batch 16 --name $name --no-test > logs/$name.log 2>&1
  echo "$name: $(tail -1 runs/stage1/$name/results.csv | cut -d, -f1,8)"
done

# evaluate
cd stage1
python corruption_benchmark.py --data ../datasets/synth --out ../runs/stage1/benchmark_synthonly \
  --model "Round 1: clean only=../runs/stage1/synthonly_r1_clean/weights/best.pt" \
  --model "Round 2: + flat lighting=../runs/stage1/synthonly_r2_flat/weights/best.pt" \
  --model "Round 3: + flat + faint=../runs/stage1/synthonly_r3_flat_faint/weights/best.pt" 2>&1 | grep -vE "Ultralytics|it/s"
REF=()
[ -f /workspace/angelina_only.pt ] && REF=(--model "Reference: trained on Angelina=/workspace/angelina_only.pt")
python eval_real.py --out ../runs/stage1/real_test_synthonly.json \
  --model "Round 1: clean only=../runs/stage1/synthonly_r1_clean/weights/best.pt" \
  --model "Round 2: + flat lighting=../runs/stage1/synthonly_r2_flat/weights/best.pt" \
  --model "Round 3: + flat + faint=../runs/stage1/synthonly_r3_flat_faint/weights/best.pt" \
  "${REF[@]}" 2>&1 | grep REAL
echo ALL_DONE
