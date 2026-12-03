"""Train the Stage 2 braille -> LaTeX translator, and run the noise-robustness experiment.

Experiment: a model trained on clean pairs vs one trained with simulated Stage 1 errors,
both tested on the same test set corrupted at 0 / 5 / 10 / 20% of cells.

    python stage2/train_translator.py --noise 0.0  --name clean
    python stage2/train_translator.py --noise 0.15 --name noise
    python stage2/train_translator.py --plot clean noise      # robustness graph
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import PAD, Seq2Seq, Vocab, pad_batch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "stage2"
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]


# ------------------------------------------------------------------ simulated Stage 1 errors
def corrupt(braille, rate, r):
    """Each non-blank cell is hit with probability `rate` by one Stage 1-style error:
    flip one dot (misread), drop the cell (missed detection), or insert a spurious cell (false positive)."""
    out = []
    for ch in braille:
        m = ord(ch) - 0x2800
        if m == 0 or r.random() >= rate:
            out.append(ch)
            continue
        kind = r.random()
        if kind < 0.6:                                   # misread one dot
            m2 = m ^ (1 << r.randrange(6))
            out.append(chr(0x2800 + m2))
        elif kind < 0.85:                                # cell missed entirely
            pass
        else:                                            # extra cell detected
            out.extend([ch, chr(0x2800 + r.randrange(1, 64))])
    return "".join(out)


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}


def norm(s):
    return " ".join(s.split())


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, rows, src_vocab, tgt_vocab, device, rate, seed=0):
    """Exact match and character error rate on `rows` with a FIXED corruption (same for every model)."""
    model.eval()
    r = random.Random(seed)
    srcs = [corrupt(x["braille"], rate, r) for x in rows]
    preds = []
    for i in range(0, len(rows), 256):
        src = pad_batch([src_vocab.encode(s) or [0] for s in srcs[i:i + 256]]).to(device)
        preds += [tgt_vocab.decode(p.tolist()) for p in model.greedy(src)]
    exact = [norm(p) == norm(x["latex"]) for p, x in zip(preds, rows)]
    cer = sum(edit_distance(norm(p), norm(x["latex"])) for p, x in zip(preds, rows)) / sum(len(norm(x["latex"])) for x in rows)
    wrong = [e for e, x in zip(exact, rows) if x["correct"] is False]
    return {"exact": sum(exact) / len(rows), "cer": cer,
            "wrong_math_kept": (sum(wrong) / len(wrong)) if wrong else None,
            "examples": [(s, p, x["latex"]) for s, p, x in list(zip(srcs, preds, rows))[:5]]}


def train(args):
    torch.manual_seed(args.seed)
    r = random.Random(args.seed)
    data = load(args.data)
    src_vocab = Vocab({c for x in data["train"] for c in x["braille"]} | {chr(0x2800 + m) for m in range(64)})
    tgt_vocab = Vocab({c for x in data["train"] for c in x["latex"]})
    config = dict(d=args.d, heads=args.heads, layers=args.layers, ff=args.d * 4, dropout=0.1)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = Seq2Seq(len(src_vocab), len(tgt_vocab), **config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.name}: {n_params / 1e6:.1f}M params, noise={args.noise}, device={device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(data["train"]) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.05)

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        train_rows = data["train"][:]
        r.shuffle(train_rows)
        for i in range(0, len(train_rows), args.batch):
            batch = train_rows[i:i + args.batch]
            # noise-trained model: fresh random corruption every time it sees an example (rate up to args.noise)
            srcs = [corrupt(x["braille"], r.uniform(0, args.noise), r) if args.noise else x["braille"] for x in batch]
            src = pad_batch([src_vocab.encode(s) or [0] for s in srcs]).to(device)
            tgt = pad_batch([tgt_vocab.encode(x["latex"], bos_eos=True) for x in batch]).to(device)
            logits = model(src, tgt[:, :-1])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(batch), n + len(batch)
        val = evaluate(model, data["val"], src_vocab, tgt_vocab, device, 0.0)
        history.append({"epoch": ep, "train_loss": tot / n, "val_exact": val["exact"], "val_cer": val["cer"]})
        print(f"  ep {ep:2}  loss {tot / n:.3f}  val exact {val['exact']:.3f}  cer {val['cer']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if val["exact"] >= best:
            best = val["exact"]
            torch.save({"state_dict": model.state_dict(), "config": config, "src_itos": src_vocab.itos,
                        "tgt_itos": tgt_vocab.itos, "train_noise": args.noise}, out / "model.pt")

    # robustness on the held-out TEST set, same corruption for every model (seeded)
    ck = torch.load(out / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    results = {}
    for rate in NOISE_LEVELS:
        res = evaluate(model, data["test"], src_vocab, tgt_vocab, device, rate, seed=1234)
        results[str(rate)] = res
        print(f"  TEST noise {rate:.0%}: exact {res['exact']:.3f}  cer {res['cer']:.3f}  wrong-math kept {res['wrong_math_kept']:.3f}")
    for s, p, gold in results["0.1"]["examples"][:3]:
        print(f"    {s}  ->  {p!r}   (gold {gold!r})")
    json.dump({"history": history, "test": results, "params": n_params, "noise": args.noise},
              open(out / "results.json", "w"), indent=1, ensure_ascii=False)


def plot(names):
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = ["#d9822b", "#2a6fdb", "#2f9e6e"]
    for name, c in zip(names, colors):
        res = json.load(open(RUNS / name / "results.json"))
        xs = [float(k) * 100 for k in res["test"]]
        label = f"{name} (trained with noise {res['noise']:.0%})" if res["noise"] else f"{name} (trained on clean braille)"
        a1.plot(xs, [v["exact"] * 100 for v in res["test"].values()], "o-", color=c, lw=2, label=label)
        h = res["history"]
        a2.plot([e["epoch"] for e in h], [e["train_loss"] for e in h], color=c, lw=2, label=name)
    a1.set(xlabel="Corrupted braille cells in test input (%)", ylabel="Exact match (%)",
           title="Stage 2 robustness to Stage 1 errors", ylim=(0, 102))
    a2.set(xlabel="epoch", ylabel="training loss", title="Stage 2 training loss")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RUNS / "robustness.png", dpi=150)
    print("saved", RUNS / "robustness.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "ueb_pairs.jsonl"))
    ap.add_argument("--name", default="clean")
    ap.add_argument("--noise", type=float, default=0.0, help="max fraction of cells corrupted per training example")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", nargs="*")
    a = ap.parse_args()
    plot(a.plot) if a.plot else train(a)
