"""Baseline Translator: read the braille left to right with the UEB table in braille.py.

How it works (and nothing more):
- try a two-cell sign before a one-cell sign (UEB operators and brackets are two cells)
- one flag for numeric mode: on after the numeric indicator, where the a-j cells are digits and
  the decimal point and fraction line stay inside the number; any other cell turns it off
- a blank cell becomes a space, a cell that is not in the table becomes "?"
- a "?" does not end numeric mode: one unreadable cell inside a number must not turn the digits
  after it into letters a-j

Deliberately dumb about everything else (fractions, powers, noise), which is exactly why the
transformer should beat it. It exists to prove swappability and give a floor on the graphs.
Build the table from braille.SIGNS / LETTERS / DIGITS. Do not type braille glyphs here.
"""
from braille import BLANK, DIGITS, LETTERS, SIGNS, cells

TABLE = {cells(spec): token for spec, token in {**LETTERS, **SIGNS}.items()}  # one- and two-cell keys
DIGIT = {cells(spec): digit for spec, digit in DIGITS.items()}
NUMERIC = cells("3456")
IN_NUMBER = {cells("256"), cells("34")}  # decimal point and fraction line keep numeric mode on


class LookupTranslator:
    def translate(self, braille: str) -> str:
        text = braille.replace(" ", BLANK)
        out, numeric, i = [], False, 0
        while i < len(text):
            pair, cell = text[i:i + 2], text[i]
            if len(pair) == 2 and pair in TABLE:
                out.append(TABLE[pair])
                numeric = False
                i += 2
                continue
            if cell == NUMERIC:
                numeric = True
            elif numeric and cell in DIGIT:
                out.append(DIGIT[cell])
            elif cell in (BLANK, "\n"):
                out.append(" " if cell == BLANK else "\n")  # a page line stays a LaTeX line
                numeric = False
            elif cell in TABLE:
                out.append(TABLE[cell])
                numeric = numeric and cell in IN_NUMBER
            else:
                out.append("?")  # numeric mode is left as it was, see the docstring
            i += 1
        return "".join(out)
