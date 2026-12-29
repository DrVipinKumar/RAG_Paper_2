import re
import numpy as np
from scipy.sparse import csr_matrix

WORD = re.compile(r"\w+")
STOP = set("a an and are as at be by did do does for from had has have how in is it its of on or that the their this to was were what when where which who whom why will with".split())


def words(t):
    return [w for w in WORD.findall(t.lower()) if w not in STOP]


class BM25:
    def __init__(self, texts, k1, b):
        self.vocab, r, c, v = {}, [], [], []
        lens = np.zeros(len(texts))
        for i, t in enumerate(texts):
            cnt = {}
            for w in words(t):
                j = self.vocab.setdefault(w, len(self.vocab))
                cnt[j] = cnt.get(j, 0) + 1
            lens[i] = sum(cnt.values())
            r += [i] * len(cnt); c += cnt.keys(); v += cnt.values()
        tf = csr_matrix((np.array(v, float), (r, c)), shape=(len(texts), len(self.vocab)))
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        idf = np.log(1 + (len(texts) - df + .5) / (df + .5))
        rows = np.repeat(np.arange(len(texts)), np.diff(tf.indptr))
        tf.data = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * lens[rows] / max(lens.mean(), 1)))
        self.m = tf.tocsc()

    def score(self, q):
        cols = [self.vocab[w] for w in words(q) if w in self.vocab]
        return np.asarray(self.m[:, cols].sum(1)).ravel() if cols else np.zeros(self.m.shape[0])


def top(scores, k=400):
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


def rrf(orders, n, k):
    s = np.zeros(n)
    for o in orders:
        s[o] += 1 / (k + 1 + np.arange(len(o)))
    return s


def pack(order, spans, budget):
    """Fill the context with ranked chunks up to exactly `budget` tokens; the
    last chunk is trimmed so every strategy hands the reader the same amount."""
    out, left, seen = [], budget, set()
    for i in order:
        d, a, b = spans[i]
        if (d, a, b) in seen:
            continue
        seen.add((d, a, b))
        b = min(b, a + left)
        out.append((d, a, b))
        left -= b - a
        if left <= 0:
            break
    return out
