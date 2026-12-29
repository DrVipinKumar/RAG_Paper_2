"""Datasets as long documents plus questions with character-level gold spans."""
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ABBREV = re.compile(r"(?:\b(?:et al|e\.g|i\.e|Fig|Figs|Dr|Mr|Mrs|Ms|Prof|vs|cf|No|Nos|St|Inc|Ltd|Corp|Co|approx|ca|Eq|Ref|Sec|U\.S|Jr|Sr)|\b[A-Z])\.$")
SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])|\n+")


@dataclass
class Doc:
    doc_id: str
    text: str
    ids: np.ndarray = None      # word-piece ids
    start: np.ndarray = None    # char offsets of each token
    end: np.ndarray = None
    word_start: np.ndarray = None
    sentences: list = field(default_factory=list)  # (char_start, char_end)


@dataclass
class Question:
    qid: str
    doc: int                    # index into the document list
    text: str
    answers: list               # reference strings
    spans: list                 # (char_start, char_end), one per reference


def sentences(text):
    """Rule-based splitter. Spans tile the text, so nothing is dropped."""
    out, prev = [], 0
    for m in SENT_END.finditer(text):
        head = text[prev:m.start()]
        if "\n" not in m.group() and ABBREV.search(head[-12:]):
            continue
        if head.strip():
            out.append((prev, m.end()))
            prev = m.end()
    if text[prev:].strip():
        out.append((prev, len(text)))
    elif out:
        out[-1] = (out[-1][0], len(text))
    return out


def annotate(doc, tokenizer):
    enc = tokenizer.encode(doc.text, add_special_tokens=False)
    doc.ids = np.array(enc.ids, dtype=np.int64)
    off = np.array(enc.offsets, dtype=np.int64)
    doc.start, doc.end = off[:, 0], off[:, 1]
    doc.word_start = np.array([not t.startswith("##") for t in enc.tokens])
    doc.sentences = sentences(doc.text)
    return doc


def _sample(questions, n, seed):
    """Round-robin over documents so no single article dominates."""
    rng = random.Random(seed)
    by_doc = {}
    for q in questions:
        by_doc.setdefault(q.doc, []).append(q)
    pools = [by_doc[k] for k in sorted(by_doc)]
    for p in pools:
        rng.shuffle(p)
    rng.shuffle(pools)
    picked, level = [], 0
    while len(picked) < n and any(len(p) > level for p in pools):
        for p in pools:
            if len(p) > level and len(picked) < n:
                picked.append(p[level])
        level += 1
    return picked


def load(name, cfg, tokenizer):
    root = Path(cfg["paths"]["data"])
    docs, qs = [], []
    if name == "squad":
        raw = json.load(open(root / "squad-dev-v1.1.json", encoding="utf-8"))["data"][: cfg.get("max_docs")]
        for art in raw:
            base, parts = 0, []
            for p in art["paragraphs"]:
                for q in p["qas"]:
                    sp = sorted({(base + a["answer_start"], base + a["answer_start"] + len(a["text"])) for a in q["answers"]})
                    qs.append(Question(q["id"], len(docs), q["question"].strip(), [a["text"] for a in q["answers"]], sp))
                parts.append(p["context"])
                base += len(p["context"]) + 2
            docs.append(Doc(art["title"], "\n\n".join(parts)))
    elif name == "covidqa":
        raw = json.load(open(root / "COVID-QA.json", encoding="utf-8"))["data"][: cfg.get("max_docs")]
        for i, art in enumerate(raw):
            p = art["paragraphs"][0]
            seen = set()
            for q in p["qas"]:
                key = q["question"].strip().lower()
                if key in seen:
                    continue
                seen.add(key)
                a = q["answers"][0]
                qs.append(Question(str(q["id"]), i, q["question"].strip(), [a["text"]], [(a["answer_start"], a["answer_start"] + len(a["text"]))]))
            docs.append(Doc(f"covid-{i}", p["context"]))
    elif name == "cuad":
        raw = json.load(open(root / "cuad-test.json", encoding="utf-8"))["data"]
        rng = random.Random(cfg["sample_seed"])
        rng.shuffle(raw)
        for i, art in enumerate(raw[: cfg["cuad_contracts"]]):
            p = art["paragraphs"][0]
            for q in p["qas"]:
                if q["answers"]:
                    m = re.search(r'related to "(.*?)".*?Details: (.*)', q["question"], re.S)
                    text = f"{m[1]}: {m[2]}" if m else q["question"]
                    qs.append(Question(q["id"], i, text, [a["text"] for a in q["answers"]],
                                       [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in q["answers"]]))
            docs.append(Doc(art["title"], p["context"]))
    else:
        raise ValueError(name)
    docs = [annotate(d, tokenizer) for d in docs]
    return docs, _sample(qs, cfg["questions"][name], cfg["sample_seed"])


# Contract questions are templates shared by every contract, so they only make
# sense inside one document. The other two sets are searched corpus-wide.
SCOPED = {"squad": False, "covidqa": False, "cuad": True}
ANSWERED = {"squad": True, "covidqa": True, "cuad": False}
