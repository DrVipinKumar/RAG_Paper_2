import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tokenizers import Tokenizer
from chunkrag import chunkers as C, data as D, metrics as M, retrieve as R

TXT = ("Heading\n\n" + " ".join(f"Sentence number {i} talks about epidemiological topic {i % 7}." for i in range(80)) + "\n\nSecond part. " + "word " * 700 + "\n\nEnd.")


@pytest.fixture(scope="module")
def doc():
    return D.annotate(D.Doc("x", TXT), Tokenizer.from_file(str(ROOT / "models/bge/tokenizer.json")))


def vecs(doc):
    return np.random.default_rng(0).normal(size=(len(C._sent_tokens(doc)), 8))


@pytest.mark.parametrize("name", ["fixed", "sentence", "recursive", "paragraph", "semantic"])
@pytest.mark.parametrize("T", [64, 256])
def test_tiles_and_respects_limit(doc, name, T):
    s = C.semantic(doc, T, vecs(doc), 80) if name == "semantic" else getattr(C, name)(doc, T)
    assert s[0][0] == 0 and s[-1][1] == len(doc.ids)
    assert all(a[1] == b[0] for a, b in zip(s, s[1:]))
    assert all(0 < b - a <= T for a, b in s)
    assert all(doc.word_start[a] for a, _ in s)


def test_placebo_keeps_lengths(doc):
    s = C.paragraph(doc, 256)
    p = C.placebo(doc, s, np.random.default_rng(1))
    assert len(p) == len(s) and p[-1][1] == len(doc.ids)
    d = np.abs(np.sort([b - a for a, b in s]) - np.sort([b - a for a, b in p]))
    assert d.max() <= 8     # only word snapping may move a cut


def test_budget_is_exact():
    out = R.pack([2, 0, 1], [(0, 0, 100), (0, 100, 200), (1, 0, 50)], 120)
    assert sum(b - a for _, a, b in out) == 120 and out[0] == (1, 0, 50)


def test_metrics():
    assert M.f1("the Denver Broncos", "Denver Broncos") == 1
    assert M.coverage((10, 20), [(0, 15), (15, 18)]) == pytest.approx(.8)
    assert M.coverage((10, 20), [(0, 15), (5, 30)]) == 1
