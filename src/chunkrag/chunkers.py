"""Chunkers. Each returns token spans (start, end) that tile the document,
except the overlap variant, whose spans intentionally repeat text."""
import re
import numpy as np


def _snap(doc, pos):
    """Move a cut back to the nearest word start so words are never halved."""
    n = len(doc.ids)
    if pos >= n:
        return n
    while pos > 0 and not doc.word_start[pos]:
        pos -= 1
    return pos


def _tok(doc, char):
    return int(np.searchsorted(doc.start, char, side="left"))


def from_lengths(doc, lengths):
    """Cut the token stream using a sequence of lengths."""
    n, cuts, pos = len(doc.ids), [0], 0
    for length in lengths:
        pos += int(length)
        c = _snap(doc, min(pos, n))
        if c > cuts[-1]:
            cuts.append(c)
    if cuts[-1] < n:
        cuts.append(n)
    return list(zip(cuts[:-1], cuts[1:]))


def fixed(doc, T, overlap=0.0):
    n, step, out, a = len(doc.ids), None, [], 0
    step = max(1, int(round(T * (1 - overlap))))
    while a < n:
        b = _snap(doc, min(a + T, n))
        if b <= a:
            b = min(a + T, n)
        out.append((a, b))
        if b >= n:
            break
        nxt = b if overlap == 0 else _snap(doc, a + step)
        a = nxt if nxt > a else b
    return out


def _sent_tokens(doc):
    cuts = sorted({_tok(doc, s) for s, _ in doc.sentences} | {0, len(doc.ids)})
    return list(zip(cuts[:-1], cuts[1:]))


def _split_long(doc, a, b, T):
    out = []
    while b - a > T:
        c = _snap(doc, a + T)
        c = c if c > a else a + T
        out.append((a, c))
        a = c
    out.append((a, b))
    return out


def _pack(doc, units, T):
    """Greedy left-to-right merge of consecutive units up to T tokens."""
    out, cur = [], None
    for a, b in units:
        for a2, b2 in _split_long(doc, a, b, T):
            if cur and b2 - cur[0] <= T:
                cur = (cur[0], b2)
            else:
                if cur:
                    out.append(cur)
                cur = (a2, b2)
    if cur:
        out.append(cur)
    return out


def sentence(doc, T):
    return _pack(doc, _sent_tokens(doc), T)


def _para_tokens(doc):
    sep = r"\n\s*\n" if len(re.findall(r"\n\s*\n", doc.text)) >= 3 else r"\n"
    cuts = {0, len(doc.ids)} | {_tok(doc, m.end()) for m in re.finditer(sep, doc.text)}
    cuts = sorted(cuts)
    return list(zip(cuts[:-1], cuts[1:]))


def _within(units, a, b):
    return [(max(x, a), min(y, b)) for x, y in units if x < b and y > a]


def recursive(doc, T):
    """Paragraph -> sentence -> word separators, merging small pieces up to T."""
    sents, units = _sent_tokens(doc), []
    for a, b in _para_tokens(doc):
        units += [(a, b)] if b - a <= T else _within(sents, a, b)
    return _pack(doc, units, T)


def paragraph(doc, T, min_tokens=16):
    """One paragraph per chunk; headings join the next paragraph; long ones are
    split at sentence ends."""
    sents, out, carry = _sent_tokens(doc), [], None
    for a, b in _para_tokens(doc):
        a = carry if carry is not None else a
        carry = None
        if b - a < min_tokens and b < len(doc.ids):
            carry = a
            continue
        out += [(a, b)] if b - a <= T else _pack(doc, _within(sents, a, b), T)
    return out


def semantic(doc, T, sent_vecs, percentile):
    """Cut where the mean vectors of the two sentences on each side differ most
    (distance above the document's percentile); cap segments at T tokens."""
    units = _sent_tokens(doc)
    if len(units) < 4:
        return _pack(doc, units, T)
    v, dist = sent_vecs, []
    for i in range(1, len(units)):
        left, right = v[max(0, i - 2):i].mean(0), v[i:i + 2].mean(0)
        dist.append(1 - left @ right / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-9))
    thr = np.percentile(dist, percentile)
    out, seg = [], [units[0]]
    for d, u in zip(dist, units[1:]):
        if d > thr:
            out += _pack(doc, seg, T)
            seg = []
        seg.append(u)
    return out + _pack(doc, seg, T)


def placebo(doc, spans, rng):
    """Length-matched permutation control: same multiset of chunk lengths,
    random order, so boundaries carry no information about content."""
    lengths = np.array([b - a for a, b in spans])
    return from_lengths(doc, rng.permutation(lengths))
