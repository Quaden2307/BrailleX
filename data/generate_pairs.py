"""Generate (UEB braille, LaTeX) training pairs for BrailleX Stage 2.

SymPy builds each expression once; LaTeX (the label) and presentation MathML both come
from that one object. MathML goes through the MathCAT CLI to get UEB braille (the input).

Usage:
    export MATHCAT_RULES=$(ls -d ~/.cargo/registry/src/*/mathcat-0.7.8)/Rules
    python data/generate_pairs.py --n 10000 --out data/ueb_pairs.jsonl
"""
import argparse
import json
import random
import re
import subprocess
import sys
from collections import Counter

from sympy import Add, Eq, Integer, Lt, Gt, Le, Ge, Mul, Pow, Rational, Symbol, simplify
from sympy.printing.mathml import mathml
from sympy.printing.latex import latex

E = dict(evaluate=False)
VARS = [Symbol(v) for v in "xyna"]


# ---------- small builders that never auto-simplify ----------
def num(r):
    return Integer(r.randint(0, 99) if r.random() < 0.8 else r.randint(100, 999))

def small(r, lo=1, hi=12):
    return Integer(r.randint(lo, hi))

def frac(p, q):
    """p/q exactly as written (2/4 stays 2/4)."""
    return Pow(q, -1, **E) if p == 1 else Mul(Integer(p), Pow(Integer(q), -1, **E), **E)

def term(coef, var):
    """coef*var, with 1x -> x and -1x -> -x."""
    if coef == 1:
        return var
    if coef == -1:
        return Mul(-1, var, **E)
    return Mul(Integer(coef), var, **E)

def plus_or_minus(r, a, b):
    return Add(a, b if r.random() < 0.5 else Mul(-1, b, **E), **E)

def nonzero(r, lo=-12, hi=12):
    while True:
        v = r.randint(lo, hi)
        if v:
            return v


# ---------- categories (school math) ----------
def arithmetic(r):
    k = r.choice(["add2", "add3", "times"])
    if k == "add2":
        return plus_or_minus(r, num(r), num(r)), None
    if k == "add3":
        # flat a +/- b +/- c (nesting Add makes SymPy print brackets in LaTeX but not MathML)
        return Add(num(r), *[n if r.random() < 0.5 else Mul(-1, n, **E) for n in (num(r), num(r))], **E), None
    return ("TIMES", small(r, 0, 12), small(r, 0, 12)), None

def arithmetic_equation(r):
    """a op b = c, deliberately wrong ~30% of the time (model must not 'fix' it)."""
    a, b = small(r, 0, 50), small(r, 0, 50)
    op = r.choice(["+", "-", "*"])
    true = {"+": a + b, "-": a - b, "*": a * b}[op]
    wrong = r.random() < 0.3
    c = true + (nonzero(r, -3, 3) if wrong else 0)
    if op == "*":
        return ("TIMES_EQ", a, b, Integer(c)), not wrong
    lhs = Add(a, b, **E) if op == "+" else Add(a, Mul(-1, b, **E), **E)
    return Eq(lhs, Integer(c), **E), not wrong

def fractions(r):
    p1, q1, p2, q2 = small(r, 1, 9), small(r, 2, 12), small(r, 1, 9), small(r, 2, 12)
    k = r.choice(["single", "sum", "equal"])
    if k == "single":
        return frac(int(p1), int(q1)), None
    if k == "sum":
        return plus_or_minus(r, frac(int(p1), int(q1)), frac(int(p2), int(q2))), None
    m = small(r, 2, 5)
    wrong = r.random() < 0.3
    p2, q2 = int(p1 * m), int(q1 * m) + (1 if wrong else 0)
    return Eq(frac(int(p1), int(q1)), frac(p2, q2), **E), not wrong

def exponents(r):
    x = r.choice(VARS)
    k = r.choice(["var", "num", "product", "poly"])
    if k == "var":
        return Pow(x, small(r, 2, 9), **E), None
    if k == "num":
        return Pow(small(r, 2, 12), small(r, 2, 5), **E), None
    if k == "product":
        return ("POWPROD", x, small(r, 2, 9), small(r, 2, 9)), None
    return Add(term(nonzero(r, -9, 9), Pow(x, 2, **E)), term(nonzero(r, -9, 9), x), **E), None

def roots(r):
    x = r.choice(VARS)
    k = r.choice(["sqrt_num", "sqrt_expr", "cbrt"])
    if k == "sqrt_num":
        return Pow(Integer(r.choice([4, 9, 16, 25, 36, 49, 64, 81, 100, 2, 3, 5, 8, 12, 50])), Rational(1, 2), **E), None
    if k == "sqrt_expr":
        return Pow(plus_or_minus(r, x, small(r)), Rational(1, 2), **E), None
    return ("CBRT", r.choice([8, 27, 64, 125])), None

def linear(r):
    x = r.choice(VARS)
    a, b, c = nonzero(r), small(r, 1, 20), Integer(r.randint(-30, 30))
    k = r.choice(["axb", "paren", "both_sides"])
    if k == "axb":
        return Eq(plus_or_minus(r, term(a, x), b), c, **E), None
    if k == "paren":
        return Eq(Mul(Integer(abs(a) + 1), plus_or_minus(r, x, b), **E), c, **E), None
    return Eq(plus_or_minus(r, term(a, x), b), plus_or_minus(r, term(nonzero(r), x), small(r, 1, 20)), **E), None

def inequality(r):
    x = r.choice(VARS)
    rel = r.choice([Lt, Gt, Le, Ge])
    return rel(plus_or_minus(r, term(nonzero(r), x), small(r, 1, 20)), Integer(r.randint(-20, 20)), **E), None

def quadratic(r):
    x = r.choice(VARS)
    a = r.choice([1, 1, 1, 2, 3, -1])
    lhs = Add(term(a, Pow(x, 2, **E)), term(nonzero(r, -12, 12), x), Integer(nonzero(r, -20, 20)), **E)
    return Eq(lhs, 0, **E), None

def two_variable(r):
    x, y = r.sample(VARS[:2], 2)
    return Eq(plus_or_minus(r, term(nonzero(r), x), term(abs(nonzero(r)), y)), Integer(r.randint(-30, 30)), **E), None

CATEGORIES = {
    "arithmetic": (arithmetic, 0.15),
    "arithmetic_equation": (arithmetic_equation, 0.15),
    "fractions": (fractions, 0.15),
    "exponents": (exponents, 0.12),
    "roots": (roots, 0.08),
    "linear_equation": (linear, 0.15),
    "inequality": (inequality, 0.07),
    "quadratic": (quadratic, 0.08),
    "two_variable": (two_variable, 0.05),
}


# ---------- printing ----------
MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML">{}</math>'

def render(obj):
    """Return (latex, mathml_body). Number x number products are printed with an explicit
    times sign in BOTH outputs (SymPy alone would give '\\cdot' in LaTeX but invisible
    multiplication in MathML, i.e. '46' in braille)."""
    if isinstance(obj, tuple):
        if obj[0] == "TIMES":
            _, a, b = obj
            return f"{a} \\times {b}", f"<mrow><mn>{a}</mn><mo>&#xD7;</mo><mn>{b}</mn></mrow>"
        if obj[0] == "TIMES_EQ":
            _, a, b, c = obj
            return (f"{a} \\times {b} = {c}",
                    f"<mrow><mrow><mn>{a}</mn><mo>&#xD7;</mo><mn>{b}</mn></mrow><mo>=</mo>"
                    + (f"<mrow><mo>-</mo><mn>{-c}</mn></mrow>" if c < 0 else f"<mn>{c}</mn>") + "</mrow>")
        if obj[0] == "POWPROD":
            _, x, m, n = obj
            return (f"{x}^{{{m}}} {x}^{{{n}}}",
                    f"<mrow><msup><mi>{x}</mi><mn>{m}</mn></msup><mo>&#x2062;</mo><msup><mi>{x}</mi><mn>{n}</mn></msup></mrow>")
        if obj[0] == "CBRT":
            _, n = obj
            return f"\\sqrt[3]{{{n}}}", f"<mroot><mn>{n}</mn><mn>3</mn></mroot>"
    lx = latex(obj, order="none").replace("\\left(", "(").replace("\\right)", ")")
    mm = mathml(obj, printer="presentation", order="none").replace("\n", "")
    mm = mm.replace("&InvisibleTimes;", "&#x2062;").replace("&ApplyFunction;", "&#x2061;")
    mm = mm.replace("<mo><</mo>", "<mo>&lt;</mo>").replace("<mo>></mo>", "<mo>&gt;</mo>")  # SymPy leaves these unescaped
    return lx, mm

def consistent(lx, mm):
    """Cheap check that LaTeX and MathML say the same thing: same digits, letters and
    relation signs in the same order. Catches SymPy printing the two differently."""
    if "\\cdot" in lx:
        return False
    body = re.sub(r"\\sqrt\[(\d+)\]\{([^}]*)\}", r"{\2} \1", lx)  # MathML <mroot> puts the index last
    body = re.sub(r"\\(frac|sqrt|times|left|right|leq|geq)", " ", body)
    lx_tokens = re.findall(r"\d+|[a-z]|[<>=()+-]", body)
    mm_tokens = re.findall(r"\d+|[a-z]|[<>=()+-]", re.sub(r"<[^>]+>|&[^;]+;", " ", mm.replace("&lt;", "<").replace("&gt;", ">")))
    # \leq/\geq are words in LaTeX but symbols in MathML; compare everything else
    norm = lambda ts: [t for t in ts if t not in "<>="]
    return norm(lx_tokens) == norm(mm_tokens)


def to_braille(mathml_lines, cli, code):
    res = subprocess.run([cli, code], input="\n".join(mathml_lines) + "\n",
                         capture_output=True, text=True, check=True)
    out = res.stdout.splitlines()
    assert len(out) == len(mathml_lines), "MathCAT CLI returned a different number of lines"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000, help="target number of unique pairs")
    ap.add_argument("--out", default="data/ueb_pairs.jsonl")
    ap.add_argument("--code", default="UEB", help="UEB or Nemeth")
    ap.add_argument("--cli", default="mathcat_cli/target/release/mathcat_cli")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    r = random.Random(args.seed)
    names = list(CATEGORIES)
    weights = [CATEGORIES[k][1] for k in names]
    rows, seen, dropped = [], set(), Counter()

    attempts = 0
    while len(rows) < args.n and attempts < args.n * 50:
        attempts += 1
        cat = r.choices(names, weights)[0]
        obj, correct = CATEGORIES[cat][0](r)
        lx, mm = render(obj)
        if lx in seen:
            continue
        if not consistent(lx, mm):
            dropped["latex_mathml_mismatch"] += 1
            continue
        seen.add(lx)
        rows.append({"category": cat, "latex": lx, "mathml": MATH.format(mm), "correct": correct})

    brailles = to_braille([row["mathml"] for row in rows], args.cli, args.code)
    out = []
    for row, b in zip(rows, brailles):
        if b.startswith("ERROR") or not b.strip():
            dropped["mathcat_error"] += 1
            continue
        row["braille"] = b
        out.append(row)

    r.shuffle(out)
    n = len(out)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, row in enumerate(out):
            split = "train" if i < 0.8 * n else "val" if i < 0.9 * n else "test"
            rec = {"id": f"{args.code.lower()}-{i:06d}", "split": split, "category": row["category"],
                   "braille": row["braille"], "latex": row["latex"], "correct": row["correct"],
                   "code": args.code, "mathml": row["mathml"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"wrote {n} pairs to {args.out}", file=sys.stderr)
    print("by category:", dict(Counter(row["category"] for row in out)), file=sys.stderr)
    print("dropped:", dict(dropped), file=sys.stderr)


if __name__ == "__main__":
    main()
