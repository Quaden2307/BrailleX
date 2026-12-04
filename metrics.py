"""Scoring shared by both stages.

evaluate.py normalizes both strings first, then calls cer() and exact():
  braille -> braille.normalize()   (blank cells unified, layout blanks dropped)
  LaTeX   -> norm_latex()          (all whitespace removed)
"""
from rapidfuzz.distance import Levenshtein


def norm_latex(latex: str) -> str:
    """Remove all whitespace, so "1 + 2" and "1+2" count as the same answer."""
    return "".join(latex.split())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance. Use rapidfuzz.distance.Levenshtein.distance."""
    return Levenshtein.distance(a, b)


def cer(preds: list[str], refs: list[str]) -> float:
    """Character error rate over the whole set: sum of edit distances / sum of len(ref).

    Summed over the set rather than averaged per item, so one short line cannot swing the score.
    It can go above 1. Return 0.0 when every reference is empty.
    """
    total = sum(len(ref) for ref in refs)
    errors = sum(edit_distance(pred, ref) for pred, ref in zip(preds, refs, strict=True))
    return errors / total if total else 0.0


def exact(preds: list[str], refs: list[str]) -> float:
    """Fraction of items where pred == ref."""
    hits = sum(pred == ref for pred, ref in zip(preds, refs, strict=True))
    return hits / len(refs) if refs else 0.0
