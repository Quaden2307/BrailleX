"""Unicode braille helpers and the UEB sign table. The one place cell mappings live.

A cell is written by its dot numbers: "3456" is the numeric indicator and "0" is a blank
cell. Braille glyphs look alike, so do not type them by hand. Build them with cells() and
check them with dots().

    python braille.py encode "3456 1 5 235 3456 12"   # dot numbers -> glyphs (this is 1+2)
    python braille.py decode "<braille text>"         # glyphs -> dot numbers
    python braille.py table                           # print the UEB table
"""
import re
import sys

BLANK = "\u2800"  # the blank braille cell. Models and scoring use this, never an ASCII space.

# UEB signs, checked against the ICEB "Guidelines for Technical Material" (2014).
# Keys are dot numbers (a two-cell sign is two groups). Values are the naive LaTeX token the
# lookup baseline emits. Add a sign only after checking it there or against MathCAT output.
SIGNS = {
    # indicators: no LaTeX of their own
    "3456": "",           # numeric indicator: the a-j cells that follow are digits
    "56": "",             # grade 1 indicator: the next cell is a plain letter
    # operations, comparisons and brackets: two cells each
    "5 235": "+",
    "5 36": "-",
    "5 236": "\\times ",
    "5 256": "\\cdot ",
    "5 34": "\\div ",
    "5 2356": "=",
    "4 126": "<",
    "4 345": ">",
    "5 126": "(",
    "5 345": ")",
    # inside a number
    "256": ".",           # decimal point
    "34": "/",            # simple numeric fraction line, as in 1/2
    # structure: these naive tokens are only right in easy cases
    "35": "^",            # superscript indicator
    "26": "_",            # subscript indicator
    "146": "\\sqrt{",     # open radical
    "346": "}",           # close radical (this cell is the plus sign in Nemeth, not in UEB)
    "12356": "\\frac{",   # general fraction open
    "46 34": "}{",        # general fraction line
    "23456": "}",         # general fraction close
    "126": "{",           # braille grouping open
    "345": "}",           # braille grouping close
}

LETTERS = dict(zip(
    "1 12 14 145 15 124 1245 125 24 245 13 123 134 1345 135 1234 12345 1235 234 2345 "
    "136 1236 2456 1346 13456 1356".split(),
    "abcdefghijklmnopqrstuvwxyz",
))

# The same cells as letters a-j. They are digits only in numeric mode (after 3456).
DIGITS = dict(zip("1 12 14 145 15 124 1245 125 24 245".split(), "1234567890"))


def _cell(part: str) -> str:
    if part == "0":
        return BLANK
    if not part or set(part) - set("123456") or len(set(part)) != len(part):
        raise ValueError(f"bad cell {part!r}: use dot numbers 1-6 such as 3456, or 0 for a blank")
    return chr(0x2800 + sum(1 << (int(d) - 1) for d in part))


def cells(spec: str) -> str:
    """Dot numbers -> braille text. "0" is a blank cell and "/" starts a new line."""
    return "".join("\n" if part == "/" else _cell(part) for part in spec.split())


def dots(text: str) -> str:
    """Braille text -> dot numbers, the inverse of cells(). An ASCII space reads as a blank."""
    out = []
    for ch in text:
        if ch == "\n":
            out.append("/")
        elif ch in (" ", BLANK):
            out.append("0")
        elif 0x2800 < ord(ch) <= 0x283F:
            bits = ord(ch) - 0x2800
            out.append("".join(str(i + 1) for i in range(6) if bits >> i & 1))
        else:
            raise ValueError(f"not a 6-dot braille cell: {ch!r}")
    return " ".join(out)


def normalize(text: str) -> str:
    """Canonical braille for scoring.

    Blank cells become U+2800, runs of blanks collapse to one, and blanks at line ends and
    empty lines are dropped. Those are page layout, not content.
    """
    lines = []
    for line in text.replace(" ", BLANK).splitlines():
        line = re.sub(BLANK + "+", BLANK, line).strip(BLANK)
        if line:
            lines.append(line)
    return "\n".join(lines)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "encode":
        print(cells(args[1]))
    elif len(args) == 2 and args[0] == "decode":
        print(dots(args[1]))
    elif args == ["table"]:
        tables = (("UEB signs", SIGNS), ("letters", LETTERS), ("digits (after 3456)", DIGITS))
        for title, table in tables:
            print(f"\n{title}")
            for spec, token in table.items():
                print(f"  {spec:<8} {cells(spec):<3} {token!r}")
    else:
        sys.exit(__doc__)
