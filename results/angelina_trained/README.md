# Comparison only: models trained partly on Angelina

These are NOT the main Stage 1 result. The plan is to train on synthetic pages only and keep real data
(Angelina, DSBI) for testing. The main models are `models/stage1/synthonly_*.pt` and their results are
in `results/stage1_*synthonly*` and `results/stage1_rounds.png` / `results/stage1_sim_to_real.png`.

| Model (`models/stage1/angelina_trained/`) | How it was trained |
|---|---|
| `angelina_only.pt` | COCO -> Angelina train split (191 braille pages + 44 negatives), 50 epochs |
| `synth_clean_baseline.pt`, `synth_r2_plus_flat.pt`, `synth_r3_plus_flat_faint.pt` | Started from `angelina_only.pt`, then synthetic pages only, 25 epochs |
| `mixed_synth_angelina.pt` | Started from `angelina_only.pt`, synthetic (round 3) + Angelina train, 25 epochs |

Their real-photo numbers here are only measured on Angelina's 50 user-upload test photos, which they did not train on.
`stage1_pretrained_vs_scratch.png` is the COCO-pretrained vs random-init comparison on Angelina.
