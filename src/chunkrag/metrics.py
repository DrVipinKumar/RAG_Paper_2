import re
import string
from collections import Counter

PUNCT = set(string.punctuation) | set("‐‑–—’‘“”")


def norm(s):
    s = "".join(" " if c in "‐‑–—-" else c for c in s.lower())
    s = "".join(c for c in s if c not in PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    same = sum((Counter(p) & Counter(g)).values())
    return 0.0 if same == 0 else 2 * same / (len(p) + len(g))


def scores(pred, golds):
    return max(f1(pred, g) for g in golds), float(any(norm(pred) == norm(g) for g in golds))


def coverage(span, pieces):
    """Share of the characters of `span` present in the union of pieces."""
    s, e = span
    hit = sorted((max(a, s), min(b, e)) for a, b in pieces if a < e and b > s)
    tot, last = 0, s
    for a, b in hit:
        a = max(a, last)
        if b > a:
            tot += b - a
            last = b
    return tot / max(e - s, 1)
