"""Baseline Translator: read the braille left to right with the UEB table in braille.py. TODO(caden)

How it works (and nothing more):
- try a two-cell sign before a one-cell sign (UEB operators and brackets are two cells)
- one flag for numeric mode: on after the numeric indicator, where the a-j cells are digits and
  the decimal point and fraction line stay inside the number; any other cell turns it off
- a blank cell becomes a space, a cell that is not in the table becomes "?"

Deliberately dumb about everything else (fractions, powers, noise), which is exactly why the
transformer should beat it. It exists to prove swappability and give a floor on the graphs.
Build the table from braille.SIGNS / LETTERS / DIGITS. Do not type braille glyphs here.
"""


class LookupTranslator:
    def translate(self, braille: str) -> str:
        raise NotImplementedError("TODO(caden)")
