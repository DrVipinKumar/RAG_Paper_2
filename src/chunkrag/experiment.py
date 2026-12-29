"""Runs every chunking configuration and stores question-level results.

Progress is checkpointed at fine granularity: chunk indexing per dataset,
reader answers every few questions, oracle answers and generator answers per
question. If a run is interrupted it resumes from the last saved step instead
of starting over. Final files are written atomically, with the completion
marker (`*.index.json`) written last.
"""
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from . import chunkers as C
from . import data as D
from .checkpoint import atomic_bytes, atomic_csv, atomic_json, read_csv, read_json
from .metrics import coverage, norm, scores
from .retrieve import BM25, pack, rrf, top

CORE = ["fixed", "overlap", "sentence", "recursive", "paragraph", "semantic", "parentchild"]
RET_COLS = "config dataset qid doc retriever budget cov sent_cov intact ans_hit severed severed_sent pieces".split()
ANS_COLS = "config dataset qid doc retriever budget reader f1 em pred".split()
READ_BATCH = 24
CACHE_VERSION = 2


def plan(cfg):
    T, out = cfg["target_tokens"], []
    for s in CORE:
        out.append(dict(name=s, base=s, T=T, group="core"))
    for s in cfg["placebo_strategies"]:
        for k in cfg["placebo_seeds"]:
            out.append(dict(name=f"placebo-{s}-s{k}", base=s, T=T, seed=k, group="placebo"))
    for t in cfg["size_sweep"]:
        for s in ("fixed", "sentence", "recursive"):
            out.append(dict(name=f"{s}-T{t}", base=s, T=t, group="size"))
    for o in cfg["overlap_sweep"]:
        out.append(dict(name=f"overlap-{int(o * 100)}", base="overlap", T=T, overlap=o, group="overlap"))
    for p in cfg["semantic_sweep"]:
        out.append(dict(name=f"semantic-p{p}", base="semantic", T=T, percentile=p, group="semantic"))
    return out


def chunk(doc, c, cfg, sent_vecs):
    """Returns (indexed spans, spans handed to the reader)."""
    b, T = c["base"], c["T"]
    if b == "fixed":
        s = C.fixed(doc, T)
    elif b == "overlap":
        s = C.fixed(doc, T, c.get("overlap", 0.2))
    elif b in ("sentence", "recursive", "paragraph"):
        s = getattr(C, b)(doc, T)
    elif b == "semantic":
        s = C.semantic(doc, T, sent_vecs, c.get("percentile", cfg["semantic_percentile"]))
    elif b == "parentchild":
        parents = C.sentence(doc, T)
        kids, back = [], []
        for a, e in parents:
            for k in C._pack(doc, C._within(C._sent_tokens(doc), a, e), 64):
                kids.append(k)
                back.append((a, e))
        return kids, back
    else:
        raise ValueError(b)
    if "seed" in c:
        s = C.placebo(doc, s, np.random.default_rng([c["seed"], len(doc.ids)]))
    return s, s


def chars(doc, a, b):
    return int(doc.start[a]), int(doc.end[b - 1])


def evidence_sentence(doc, span):
    s, e = span
    hit = [(a, b) for a, b in doc.sentences if a < e and b > s]
    if not hit:
        return span
    a, b = hit[0][0], hit[-1][1]
    t = doc.text[a:b]
    return a + len(t) - len(t.lstrip()), b - (len(t) - len(t.rstrip()))


class Run:
    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.out = Path(cfg["paths"]["results"])
        (self.out / "per_question").mkdir(parents=True, exist_ok=True)
        self.ckpt = self.out / "checkpoints"
        self.tk = Tokenizer.from_file(str(Path(cfg["paths"]["models"]) / "bge" / "tokenizer.json"))
        from .models import Embedder, Reader       # lazy: analysis and paper builds do not need OpenVINO
        self.emb, self.reader = Embedder(cfg, self.tk), Reader(cfg, self.tk)
        self.sets = {}
        for name in ("squad", "covidqa", "cuad"):
            docs, qs = D.load(name, cfg, self.tk)
            qids = [self.tk.encode(q.text, add_special_tokens=False).ids for q in qs]
            ev = [[evidence_sentence(docs[q.doc], s) for s in q.spans] for q in qs]
            self.sets[name] = dict(docs=docs, qs=qs, qids=qids, ev=ev, vecs=None, qv=None, sent_time=0.0)
            log(f"{name}: {len(docs)} docs, {sum(len(d.ids) for d in docs)} tokens, {len(qs)} questions")
        self._describe()

    def _describe(self):
        rows = []
        for n, s in self.sets.items():
            L = [len(d.ids) for d in s["docs"]]
            A = [len(self.tk.encode(q.answers[0], add_special_tokens=False).ids) for q in s["qs"]]
            rows.append(dict(dataset=n, documents=len(L), tokens=sum(L), median_doc_tokens=np.median(L),
                             questions=len(A), median_answer_tokens=np.median(A), mean_answer_tokens=np.mean(A),
                             scope="document" if D.SCOPED[n] else "corpus", answers_scored=D.ANSWERED[n]))
        atomic_csv(pd.DataFrame(rows), self.out / "dataset_stats.csv")

    def _cache_key(self, name):
        files = {"squad": "squad-dev-v1.1.json", "covidqa": "COVID-QA.json", "cuad": "cuad-test.json"}
        root, mr = Path(self.cfg["paths"]["data"]), Path(self.cfg["paths"]["models"])

        def sig(p):
            try:
                s = Path(p).stat()
                return [s.st_size, s.st_mtime_ns]
            except OSError:
                return None

        payload = dict(v=CACHE_VERSION, dataset=name, src=sig(root / files[name]),
                       cfg=[self.cfg.get("max_docs"), self.cfg["questions"][name], self.cfg["sample_seed"], self.cfg["cuad_contracts"]],
                       model=[sig(mr / "bge" / "model.onnx"), sig(mr / "bge" / "tokenizer.json")],
                       device=self.cfg["device"])
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def ensure_vectors(self, name):
        """Sentence vectors and query vectors, cached on disk between restarts."""
        S = self.sets[name]
        if S.get("vecs") is not None:
            return
        cdir = self.out / "cache"
        path = cdir / f"vectors-{name}.pkl"
        key = self._cache_key(name)
        try:
            with open(path, "rb") as f:
                blob = pickle.load(f)
            if blob.get("key") == key:
                S.update(vecs=blob["vecs"], qv=blob["qv"], sent_time=blob["sent_time"])
                self.log(f"{name}: loaded cached sentence/query vectors")
                return
        except Exception:
            pass
        t0 = time.time()
        vecs = [self.emb.encode([d.ids[a:b] for a, b in C._sent_tokens(d)], cache=False) for d in S["docs"]]
        sent_time = time.time() - t0
        qv = self.emb.queries([q.text for q in S["qs"]])
        S.update(vecs=vecs, qv=qv, sent_time=sent_time)
        cdir.mkdir(parents=True, exist_ok=True)
        atomic_bytes(pickle.dumps(dict(key=key, vecs=vecs, qv=qv, sent_time=sent_time), protocol=4), path)
        self.log(f"{name}: sentence embedding {sent_time:.0f}s (saved to cache)")

    def text(self, docs, p):
        a, b = chars(docs[p[0]], p[1], p[2])
        return docs[p[0]].text[a:b]

    @staticmethod
    def _load_rows(path, cols):
        df = read_csv(path, dtype={"qid": str})
        if df is None or not len(df):
            return pd.DataFrame(columns=cols)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df[cols]

    def _index_dataset(self, c, name, S, ck):
        """Chunking, embedding, retrieval and reader jobs for one dataset.
        Everything is saved so a crash during reading does not redo this work."""
        rpath, mpath, jpath = ck / f"{name}.retrieval.csv.gz", ck / f"{name}.meta.json", ck / f"{name}.reader_jobs.pkl"
        if read_json(mpath) is not None and rpath.exists() and jpath.exists():
            return
        self.ensure_vectors(name)
        docs, qs = S["docs"], S["qs"]
        budgets, prim = self.cfg["budgets"], self.cfg["primary_budget"]
        t0 = time.time()
        idx, ret = [], []
        for i, d in enumerate(docs):
            s, r = chunk(d, c, self.cfg, S["vecs"][i])
            idx += [(i, a, b) for a, b in s]
            ret += [(i, a, b) for a, b in r]
        t_chunk = time.time() - t0
        t0 = time.time()
        V = self.emb.encode([docs[i].ids[a:b] for i, a, b in idx])
        t_embed = time.time() - t0
        bm = BM25([self.text(docs, p) for p in idx], **self.cfg["bm25"])
        did = np.array([p[0] for p in idx])
        lens = np.array([b - a for _, a, b in idx])
        by_doc = {}
        for i, a, b in ret:
            by_doc.setdefault(i, set()).add((a, b))
        t0 = time.time()
        dense_all = S["qv"] @ V.T
        t_search = (time.time() - t0) / len(qs)
        meta_row = dict(config=c["name"], dataset=name, chunks=len(idx), mean_len=lens.mean(), sd_len=lens.std(),
                        p10=np.percentile(lens, 10), p90=np.percentile(lens, 90), embedded_tokens=int(lens.sum()),
                        chunk_s=t_chunk, embed_s=t_embed, sentence_embed_s=S["sent_time"] if c["base"] == "semantic" else 0.0,
                        search_ms=1000 * t_search, index_mb=V.nbytes / 1e6)
        rows_ds, read = [], {}
        core = c["group"] == "core"
        for qi, q in enumerate(qs):
            sd, sb = dense_all[qi].copy(), bm.score(q.text)
            if D.SCOPED[name]:
                sd[did != q.doc] = -9
                sb[did != q.doc] = -9
            od, ob = top(sd), top(sb)
            oh = top(rrf([od, ob], len(idx), self.cfg["rrf_k"]))
            doc = docs[q.doc]
            own = [chars(doc, a, b) for a, b in by_doc[q.doc]]
            sev = float(not any(a <= s and b >= e for s, e in q.spans for a, b in own))
            sevs = float(not any(a <= s and b >= e for s, e in S["ev"][qi] for a, b in own))
            gold = [norm(x) for x in q.answers]
            for rname, order in (("dense", od), ("bm25", ob), ("hybrid", oh)):
                for B in budgets:
                    ctx = pack(order, ret, B)
                    pc = [chars(doc, a, b) for i, a, b in ctx if i == q.doc]
                    full = " " + norm(" ".join(self.text(docs, p) for p in ctx)) + " " if D.ANSWERED[name] else ""
                    rows_ds.append((c["name"], name, q.qid, q.doc, rname, B, max(coverage(s, pc) for s in q.spans),
                                    max(coverage(s, pc) for s in S["ev"][qi]),
                                    float(any(a <= s and b >= e for s, e in q.spans for a, b in pc)),
                                    float(any(f" {x} " in full for x in gold if x)), sev, sevs, len(ctx)))
                    if D.ANSWERED[name]:
                        want = (rname == "dense" and (B == prim or (core and B in self.cfg["reader_budgets_core"]))) \
                            or (core and rname == "bm25" and B == prim)
                        if want:
                            read.setdefault((rname, B), []).append((qi, ctx))
        jobs = [dict(retriever=rname, budget=int(B), qi=int(qi), qid=str(qs[qi].qid),
                     ctx=[(int(i), int(a), int(b)) for i, a, b in ctx])
                for (rname, B), items in read.items() for qi, ctx in items]
        atomic_csv(pd.DataFrame(rows_ds, columns=RET_COLS), rpath)
        atomic_bytes(pickle.dumps({"jobs": jobs}, protocol=4), jpath)
        atomic_json(meta_row, mpath, default=float)   # written last: retrieval for this dataset is complete
        self.log(f"  {c['name']}/{name}: indexed in {time.time() - t0:.0f}s ({len(idx)} chunks, {len(jobs)} reader items)")

    def _read_dataset(self, c, name, S, ck):
        """Reader answers for one dataset, saved every READ_BATCH questions."""
        jobs = pickle.loads((ck / f"{name}.reader_jobs.pkl").read_bytes())["jobs"]
        apath = ck / f"{name}.answers.csv.gz"
        ans = self._load_rows(apath, ANS_COLS)
        done = set(zip(ans["retriever"].astype(str), ans["budget"].astype(int), ans["qid"].astype(str))) if len(ans) else set()
        pending = [j for j in jobs if (j["retriever"], int(j["budget"]), str(j["qid"])) not in done]
        if not pending:
            self.reader.cache.clear()
            return
        docs, qs = S["docs"], S["qs"]
        self.log(f"  {c['name']}/{name}: reader {len(jobs) - len(pending)}/{len(jobs)} done, {len(pending)} pending")
        for b0 in range(0, len(pending), READ_BATCH):
            batch = pending[b0:b0 + READ_BATCH]
            items = [(j["qid"], S["qids"][j["qi"]], [(docs[i], a, b) for i, a, b in j["ctx"]]) for j in batch]
            res = self.reader.answer(items)
            new = []
            for j, (d, a, b, sc) in zip(batch, res):
                q = qs[j["qi"]]
                pred = d.text[int(d.start[a]):int(d.end[b])]
                fs, em = scores(pred, q.answers)
                new.append((c["name"], name, q.qid, q.doc, j["retriever"], int(j["budget"]), "bert", fs, em, pred))
            ans = pd.concat([ans, pd.DataFrame(new, columns=ANS_COLS)], ignore_index=True)
            atomic_csv(ans, apath)
            self.log(f"    {c['name']}/{name}: saved reader answers {min(b0 + READ_BATCH, len(pending))}/{len(pending)}")
        self.reader.cache.clear()

    def config(self, c):
        f = self.out / "per_question" / f"{c['name']}.csv.gz"
        g = self.out / "per_question" / f"{c['name']}.answers.csv.gz"
        m = self.out / "per_question" / f"{c['name']}.index.json"
        if m.exists() and f.exists() and g.exists():
            shutil.rmtree(self.ckpt / c["name"], ignore_errors=True)
            return
        ck = self.ckpt / c["name"]
        ck.mkdir(parents=True, exist_ok=True)
        for name, S in self.sets.items():
            rpath = ck / f"{name}.retrieval.csv.gz"
            if not (read_json(ck / f"{name}.meta.json") is not None and rpath.exists() and (ck / f"{name}.reader_jobs.pkl").exists()):
                self._index_dataset(c, name, S, ck)
            self._read_dataset(c, name, S, ck)
            atomic_json({"config": c["name"], "dataset": name, "complete": True}, ck / f"{name}.done.json")
        ret = pd.concat([self._load_rows(ck / f"{n}.retrieval.csv.gz", RET_COLS) for n in self.sets], ignore_index=True)
        ans = pd.concat([self._load_rows(ck / f"{n}.answers.csv.gz", ANS_COLS) for n in self.sets], ignore_index=True)
        meta = [read_json(ck / f"{n}.meta.json") for n in self.sets]
        atomic_csv(ret, f)
        atomic_csv(ans, g)
        atomic_json([x for x in meta if x], m, default=float)   # completion marker, written last
        shutil.rmtree(ck, ignore_errors=True)

    def oracle_ctx(self, doc, span, B):
        a, b = np.searchsorted(doc.end, span[0], "right"), np.searchsorted(doc.start, span[1])
        s = max(0, int((a + b) // 2 - B // 2))
        return s, min(len(doc.ids), s + B)

    def oracle(self):
        """Reader ceiling: a window centred on the gold answer."""
        g = self.out / "per_question" / "oracle.answers.csv.gz"
        if g.exists():
            return
        ck = self.ckpt / "oracle"
        ck.mkdir(parents=True, exist_ok=True)
        for name in ("squad", "covidqa"):
            S = self.sets[name]
            apath, dpath = ck / f"{name}.answers.csv.gz", ck / f"{name}.done.json"
            ans = self._load_rows(apath, ANS_COLS)
            if read_json(dpath) is not None and len(ans) == len(S["qs"]):
                continue
            have = set(ans["qid"].astype(str)) if len(ans) else set()
            todo = [i for i, q in enumerate(S["qs"]) if str(q.qid) not in have]
            self.log(f"  oracle/{name}: {len(have)}/{len(S['qs'])} done, {len(todo)} pending")
            for b0 in range(0, len(todo), READ_BATCH):
                part = todo[b0:b0 + READ_BATCH]
                it = [(S["qs"][i].qid, S["qids"][i],
                       [(S["docs"][S["qs"][i].doc], *self.oracle_ctx(S["docs"][S["qs"][i].doc], S["qs"][i].spans[0], self.cfg["target_tokens"]))])
                      for i in part]
                res = self.reader.answer(it)
                new = []
                for i, (d, a, b, _) in zip(part, res):
                    q = S["qs"][i]
                    pred = d.text[int(d.start[a]):int(d.end[b])]
                    fs, em = scores(pred, q.answers)
                    new.append(("oracle", name, q.qid, q.doc, "oracle", self.cfg["target_tokens"], "bert", fs, em, pred))
                ans = pd.concat([ans, pd.DataFrame(new, columns=ANS_COLS)], ignore_index=True)
                atomic_csv(ans, apath)
                self.log(f"    oracle/{name}: saved {min(b0 + READ_BATCH, len(todo))}/{len(todo)}")
            self.reader.cache.clear()
            atomic_json({"complete": True}, dpath)
        parts = [self._load_rows(ck / f"{n}.answers.csv.gz", ANS_COLS) for n in ("squad", "covidqa")]
        atomic_csv(pd.concat(parts, ignore_index=True), g)
        shutil.rmtree(ck, ignore_errors=True)

    def generate(self):
        """Builds all prompts here, then answers them in a separate process.
        OpenVINO and llama.cpp both use the AMX tile registers of recent Intel
        processors and can disturb each other inside one process. The worker
        checkpoints every answer, so an interrupted condition resumes."""
        g, configs, todo = self.cfg["generator"], {c["name"]: c for c in plan(self.cfg)}, []
        for cond in g["conditions"]:
            f = self.out / "per_question" / f"{cond}.generator.csv.gz"
            if (f.exists() and f.stat().st_size > 0) or (cond != "oracle" and cond not in configs):
                continue
            items = []
            for name in ("squad", "covidqa"):
                S = self.sets[name]
                self.ensure_vectors(name)
                docs, qs = S["docs"], S["qs"][: g["questions"]]
                if cond != "oracle":
                    idx, ret = [], []
                    for i, d in enumerate(docs):
                        s, r = chunk(d, configs[cond], self.cfg, S["vecs"][i])
                        idx += [(i, a, b) for a, b in s]
                        ret += [(i, a, b) for a, b in r]
                    sims = S["qv"][: len(qs)] @ self.emb.encode([docs[i].ids[a:b] for i, a, b in idx]).T
                for qi, q in enumerate(qs):
                    if cond == "oracle":
                        ctx = [(q.doc, *self.oracle_ctx(docs[q.doc], q.spans[0], self.cfg["target_tokens"]))]
                    else:
                        ctx = pack(top(sims[qi]), ret, g["budget"])
                    items.append(dict(dataset=name, qid=q.qid, doc=q.doc, question=q.text, answers=q.answers,
                                      context="\n\n".join(self.text(docs, p) for p in ctx)))
            todo.append(dict(condition=cond, file=str(f), items=items, partial=str(f) + ".partial.jsonl"))
        if todo:
            job = self.out / "generator_job.json"
            atomic_json(dict(cfg=self.cfg, todo=todo), job, ensure_ascii=False)
            subprocess.run([sys.executable, str(Path(__file__).with_name("genworker.py")), str(job)], check=True)
            job.unlink(missing_ok=True)

    def all(self):
        self.oracle()
        P = plan(self.cfg)
        for i, c in enumerate(P):
            t0 = time.time()
            self.config(c)
            self.log(f"[{i + 1}/{len(P)}] {c['name']}: {time.time() - t0:.0f}s")
        if self.cfg["generator"]["enabled"]:
            self.generate()
