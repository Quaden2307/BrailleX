"""Score any model on any frozen test set. TODO(caden)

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
raise SystemExit("evaluate.py is not built yet. TODO(caden): see KICKOFF_PROMPT.md")
