"""Embedder and extractive reader, both on OpenVINO."""
import hashlib
from pathlib import Path

import numpy as np
import openvino as ov

CLS, SEP = 101, 102
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _compile(path, cfg):
    props = {"PERFORMANCE_HINT": "LATENCY"}
    if cfg["device"] == "CPU":
        props["INFERENCE_NUM_THREADS"] = cfg["threads"]
        if "BF16" in ov.Core().get_property("CPU", "OPTIMIZATION_CAPABILITIES"):
            props["INFERENCE_PRECISION_HINT"] = "bf16"
    return ov.Core().compile_model(str(path), cfg["device"], props)


class Embedder:
    def __init__(self, cfg, tokenizer):
        self.net = _compile(Path(cfg["paths"]["models"]) / "bge" / "model.onnx", cfg)
        self.tk, self.cache = tokenizer, {}

    def encode(self, id_lists, max_tokens=4096, cache=True):
        keys = [hashlib.md5(np.asarray(x, dtype=np.int32).tobytes()).digest() for x in id_lists]
        id_lists = [x[:510] for x in id_lists]      # model limit: 512 with [CLS]/[SEP]
        out = np.zeros((len(id_lists), 384), dtype=np.float32)
        todo = []
        for i, k in enumerate(keys):
            if k in self.cache:
                out[i] = self.cache[k]
            else:
                todo.append(i)
        todo.sort(key=lambda i: len(id_lists[i]))
        p = 0
        while p < len(todo):
            size = 1
            while p + size < len(todo) and (size + 1) * (len(id_lists[todo[p + size]]) + 2) <= max_tokens:
                size += 1
            batch = todo[p:p + size]
            p += size
            width = max(len(id_lists[i]) for i in batch) + 2
            x = np.zeros((len(batch), width), dtype=np.int64)
            m = np.zeros_like(x)
            for r, i in enumerate(batch):
                seq = [CLS, *id_lists[i], SEP]
                x[r, :len(seq)], m[r, :len(seq)] = seq, 1
            h = self.net({"input_ids": x, "attention_mask": m, "token_type_ids": np.zeros_like(x)})[0][:, 0]
            h = h / np.linalg.norm(h, axis=1, keepdims=True)
            for r, i in enumerate(batch):
                out[i] = h[r]
                if cache:
                    self.cache[keys[i]] = h[r].astype(np.float32)
        return out

    def queries(self, texts):
        return self.encode([self.tk.encode(QUERY_PREFIX + t, add_special_tokens=False).ids for t in texts])


class Reader:
    """BERT-base fine-tuned on SQuAD v1.1. Each context piece is read in windows
    of 256 tokens; the span with the highest start+end logit wins."""
    L, STRIDE, MAX_ANS = 256, 64, 40

    def __init__(self, cfg, tokenizer):
        self.net = _compile(Path(cfg["paths"]["models"]) / "bertsquad-12.onnx", cfg)
        self.tk, self.cache = tokenizer, {}

    def _run(self, rows):
        n = len(rows)
        ids, seg, mask = (np.zeros((n, self.L), dtype=np.int64) for _ in range(3))
        for r, (q, c) in enumerate(rows):
            seq = [CLS, *q, SEP, *c, SEP]
            ids[r, :len(seq)], mask[r, :len(seq)] = seq, 1
            seg[r, len(q) + 2:len(seq)] = 1
        res = self.net({"unique_ids_raw_output___9:0": np.arange(n), "segment_ids:0": seg, "input_mask:0": mask, "input_ids:0": ids})
        return res["unstack:0"], res["unstack:1"]

    def answer(self, items, batch=16):
        """items: list of (key, question_ids, [(doc, a, b), ...]).
        Returns one (doc, tok_start, tok_end, score) per item."""
        jobs = {}
        for key, q, pieces in items:
            q = list(q)[:64]
            room = self.L - len(q) - 3
            for doc, a, b in pieces:
                ck = (key, id(doc), a, b)
                if ck in self.cache or ck in jobs:
                    continue
                win, s = [], a
                while True:
                    e = min(s + room, b)
                    win.append((s, e))
                    if e >= b:
                        break
                    s = e - self.STRIDE
                jobs[ck] = (q, doc, win)
        flat = [(ck, q, doc, s, e) for ck, (q, doc, win) in jobs.items() for s, e in win]
        best = {}
        for i in range(0, len(flat), batch):
            part = flat[i:i + batch]
            st, en = self._run([(q, doc.ids[s:e]) for _, q, doc, s, e in part])
            for r, (ck, q, doc, s, e) in enumerate(part):
                o, n = len(q) + 2, e - s
                a, b = st[r, o:o + n], en[r, o:o + n]
                m = np.triu(a[:, None] + b[None, :]) + np.tril(np.full((n, n), -1e9), -1) + np.triu(np.full((n, n), -1e9), self.MAX_ANS)
                j = int(m.argmax())
                i0, i1 = divmod(j, n)
                sc = float(m[i0, i1])
                if ck not in best or sc > best[ck][3]:
                    best[ck] = (doc, s + i0, s + i1, sc)
        self.cache.update(best)
        out = []
        for key, _, pieces in items:
            c = [self.cache[(key, id(d), a, b)] for d, a, b in pieces]
            out.append(max(c, key=lambda t: t[3]) if c else None)
        return out
