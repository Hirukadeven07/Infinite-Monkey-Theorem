"""Build the grading agreement corpus: answer pairs labelled by math-verify.

The Rust grader is tested against tests/fixtures/grading_corpus.jsonl so its verdicts stay
close to math-verify's, which the Python version of the app used. Regenerate with:

    pip install "math-verify[antlr4_13_2]==0.9.0"
    python tools/grading_corpus.py data/math500.jsonl tools/probes.tsv > tests/fixtures/grading_corpus.jsonl
"""
from __future__ import annotations

import json
import logging
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout

FRAC = re.compile(r"^\\[dt]?frac\{(-?\d+)\}\{(\d+)\}$")


def is_correct(pred: str, gold: str) -> bool:
    logging.getLogger("math_verify").setLevel(logging.ERROR)
    from math_verify import parse, verify

    try:
        g = parse("\\boxed{" + gold + "}", parsing_timeout=None)
        p = parse("\\boxed{" + pred + "}", parsing_timeout=None)
        return bool(g and p and verify(g, p, timeout_seconds=None))
    except Exception:
        return False


def variants(g: str, rng: random.Random) -> list[str]:
    out = [g, "$" + g + "$", g.replace("\\frac", "\\dfrac"), g.replace(", ", ","), g.replace(",", ", "),
           "x = " + g, "\\text{" + g + "}", g + "."]
    if "\\left" not in g:
        out.append(g.replace("(", "\\left(").replace(")", "\\right)"))
    if re.fullmatch(r"-?\d+", g):
        n = int(g)
        out += [g + ".0", str(n + 1), str(-n), g + "\\%", g + "^\\circ", "\\$" + g, f"{n:,}", g + "\\text{ cm}"]
    if m := FRAC.match(g):
        a, b = int(m[1]), int(m[2])
        out += [f"{a}/{b}", f"{a / b:.6f}", f"{a / b:.3f}", f"{a / b}", "\\frac{%d}{%d}" % (2 * a, 2 * b),
                "\\frac{%d}{%d}" % (b, a), "-\\frac{%d}{%d}" % (a, b)]
    if "\\sqrt" in g:
        out += [g.replace("\\sqrt", "2\\sqrt", 1), g.replace("\\sqrt{", "\\sqrt[3]{", 1)]
    digits = [i for i, c in enumerate(g) if c.isdigit()]
    if digits:  # near miss: change one digit
        i = rng.choice(digits)
        out.append(g[:i] + str((int(g[i]) + rng.randint(1, 8)) % 10) + g[i + 1:])
    if "," in g:
        out.append(", ".join(p.strip() for p in reversed(g.split(","))))
    if "x" in g:
        out.append(g.replace("x", "y"))
    return out


def main() -> None:
    rng = random.Random(0)
    golds = [json.loads(line)["answer"] for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
    pairs: list[tuple[str, str]] = []
    for line in open(sys.argv[2], encoding="utf-8"):
        if line.strip():
            p, g = line.rstrip("\n").split("\t")
            pairs.append((p, g))
    for g in golds:
        pairs += [(v, g) for v in variants(g, rng)]
        pairs += [(o, g) for o in rng.sample(golds, 2)]
    uniq = list(dict.fromkeys(pairs))
    with ProcessPoolExecutor(8) as pool:
        futs = [pool.submit(is_correct, p, g) for p, g in uniq]
        for (p, g), f in zip(uniq, futs):
            try:
                ok = f.result(timeout=60)
            except FutTimeout:
                continue  # math-verify hung on this pair: leave it out
            sys.stdout.write(json.dumps({"pred": p, "gold": g, "correct": ok}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
