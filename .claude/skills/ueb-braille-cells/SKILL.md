---
name: ueb-braille-cells
description: Write, read or check braille in the BrailleX repo without getting cells wrong. Use this whenever a task touches a braille string or cell mapping, even if nobody says braille - lookup-table entries, test fixtures, doc examples, adding a UEB sign, decoding a model's output to see why a translation is wrong, or reviewing a diff that contains braille glyphs.
---

# UEB braille cells

Braille glyphs are nearly impossible to tell apart by eye, for people and for language models, and
UEB and Nemeth give the same cell different meanings. This repo has already shipped one such
mistake: its first data example used the cell with dots 346 (⠬) for plus. That is the Nemeth plus
sign. In UEB the same cell closes a square root. So the working rule is: **think in dot numbers,
and let `braille.py` produce and read the glyphs.**

## The loop

1. Write the braille you want as dot numbers, one group per cell. `0` is a blank cell.
2. Convert it: `python braille.py encode "3456 1 5 235 3456 12"`. In code, `braille.cells("...")`.
3. Decode what comes back, and anything you did not produce yourself (a fixture, a model output, a
   string in a diff): `python braille.py decode "<text>"`. Compare the dot numbers with the table,
   not the glyphs with your memory.

In Python source, prefer `cells("5 235")` over a glyph literal. A reviewer can check dot numbers
against a reference. Nobody can check a glyph by looking at it.

## Where the mappings come from

`python braille.py table` prints every sign the repo knows (`SIGNS`, `LETTERS` and `DIGITS` in
`braille.py`). That table is the single source of truth. The lookup translator imports it, so a fix
there is a fix everywhere.

To add a sign, find it in the ICEB *Guidelines for Technical Material* (iceb.org) or in real
MathCAT output, add it to `SIGNS` by dot numbers with a comment saying what it is, and run
`python -m unittest`. If you cannot find a source, do not add it. An unknown cell that shows up as
`?` is honest. A wrong mapping silently changes a student's answer.

Braille for training and test data comes from MathCAT, which applies the full UEB rules. Only
hand-build braille for tiny numeric fixtures, where the rules below are enough. Put those in a new
file next to `data/test/sample.jsonl`. The sample file itself stays fixed at 10 rows, because the
smoke test expects a known score on it.

## UEB rules you need for simple math

- **Numbers.** The numeric indicator `3456` starts a number. After it, the cells for letters a-j
  mean the digits 1-9 and 0. Numeric mode carries on through digits, the decimal point `256` and
  the simple fraction line `34`. A space or any other sign ends it, so the next number needs its
  own indicator: 1+2 is `3456 1 5 235 3456 12`.
- **Two-cell signs.** Operators and brackets are two cells: plus `5 235`, minus `5 36`, times
  `5 236`, divided by `5 34`, equals `5 2356`, parentheses `5 126` and `5 345`. Read them as a
  pair, never cell by cell.
- **Spacing.** Operation signs are unspaced. Comparison signs such as equals have a blank cell on
  each side: 1+2=3 is `3456 1 5 235 3456 12 0 5 2356 0 3456 14`.
- **Letters next to numbers.** A letter a-j straight after a digit needs the grade 1 indicator
  `56` first, otherwise it reads as another digit. Getting letters right in general (letters
  standing alone, contractions) is what MathCAT is for. Do not hand-derive it.
- **Structure.** Superscript `35`, subscript `26`, general fraction `12356 ... 46 34 ... 23456`,
  square root `146 ... 346`, braille grouping `126 ... 345`.
- **Blank cells.** A blank is U+2800 (`0` in dot numbers), not an ASCII space.
  `braille.normalize()` unifies them before scoring.

## When a translation looks wrong

Decode the input before touching any code. Most "model bugs" here turn out to be a wrong cell in
the input or the reference: a Nemeth sign in UEB data, a missing numeric indicator, an ASCII space
where a blank cell should be.

When a row and the table disagree, find out which one is wrong by checking the source, then fix
that one and say what you found. Do not give a cell a second meaning to make one row pass. `346`
cannot be both plus and close-radical, and a table that says so breaks every square root.
