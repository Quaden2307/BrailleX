"""BrailleX Stage 2: character-level braille -> LaTeX translator (seq2seq transformer).

Inference only needs this file + a checkpoint:

    from stage2.model import Translator
    t = Translator.load("models/stage2/translator_noise.pt")
    t.translate("⠼⠉⠐⠖⠼⠙")          # -> "3 + 4"
"""
import math

import torch
import torch.nn as nn

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


class Vocab:
    def __init__(self, chars):
        self.itos = SPECIALS + sorted(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, s, bos_eos=False):
        ids = [self.stoi.get(c, UNK) for c in s]
        return [BOS] + ids + [EOS] if bos_eos else ids

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i >= len(SPECIALS):
                out.append(self.itos[i])
        return "".join(out)

    def __len__(self):
        return len(self.itos)


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class Seq2Seq(nn.Module):
    """Encoder reads braille cells; decoder writes LaTeX one character at a time, attending to the cells."""

    def __init__(self, src_vocab, tgt_vocab, d=256, heads=4, layers=3, ff=1024, dropout=0.1):
        super().__init__()
        self.d = d
        self.src_emb = nn.Embedding(src_vocab, d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, d, padding_idx=PAD)
        self.pos = PositionalEncoding(d)
        self.tf = nn.Transformer(d, heads, layers, layers, ff, dropout, batch_first=True)
        self.out = nn.Linear(d, tgt_vocab)

    def encode(self, src):
        return self.tf.encoder(self.pos(self.src_emb(src) * math.sqrt(self.d)), src_key_padding_mask=src == PAD)

    def decode(self, tgt_in, memory, src):
        T = tgt_in.size(1)
        causal = torch.triu(torch.full((T, T), float("-inf"), device=tgt_in.device), 1)
        h = self.tf.decoder(self.pos(self.tgt_emb(tgt_in) * math.sqrt(self.d)), memory, tgt_mask=causal,
                            tgt_key_padding_mask=tgt_in == PAD, memory_key_padding_mask=src == PAD)
        return self.out(h)

    def forward(self, src, tgt_in):
        return self.decode(tgt_in, self.encode(src), src)

    @torch.no_grad()
    def greedy(self, src, max_len=64):
        memory = self.encode(src)
        ys = torch.full((src.size(0), 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, src)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == EOS
            if done.all():
                break
        return ys[:, 1:]


def pad_batch(seqs):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs], dtype=torch.long)


class Translator:
    """Thin inference wrapper: braille string(s) in, LaTeX string(s) out."""

    def __init__(self, model, src_vocab, tgt_vocab, device="cpu"):
        self.model, self.src_vocab, self.tgt_vocab, self.device = model.eval().to(device), src_vocab, tgt_vocab, device

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        sv, tv = Vocab([]), Vocab([])
        sv.itos, tv.itos = ck["src_itos"], ck["tgt_itos"]
        sv.stoi, tv.stoi = {c: i for i, c in enumerate(sv.itos)}, {c: i for i, c in enumerate(tv.itos)}
        model = Seq2Seq(len(sv), len(tv), **ck["config"])
        model.load_state_dict(ck["state_dict"])
        return cls(model, sv, tv, device)

    def translate(self, braille):
        single = isinstance(braille, str)
        items = [braille] if single else list(braille)
        src = pad_batch([self.src_vocab.encode(b) or [UNK] for b in items]).to(self.device)
        out = [self.tgt_vocab.decode(row.tolist()) for row in self.model.greedy(src)]
        return out[0] if single else out
