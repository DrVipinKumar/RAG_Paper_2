"""Turns question-level files into the summary CSVs and statistical tests."""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from . import data as D
from .experiment import CORE, evidence_sentence, plan

STRUCT = ["sentence", "recursive", "paragraph", "semantic"]


def _read(out, pat):
    fs = sorted(glob.glob(str(out / "per_question" / pat)))
    return pd.concat([pd.read_csv(f, dtype={"qid": str}) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def load(out):
    ret = pd.concat([pd.read_csv(f, dtype={"qid": str}) for f in sorted(glob.glob(str(out / "per_question" / "*.csv.gz")))
                     if ".answers." not in f and ".generator." not in f], ignore_index=True)
    idx = pd.DataFrame([r for f in sorted(glob.glob(str(out / "per_question" / "*.index.json"))) for r in json.load(open(f))])
    return ret, _read(out, "*.answers.csv.gz"), _read(out, "*.generator.csv.gz"), idx


def test(diff, clusters, n, rng):
    """Paired question-level differences, resampled by document.
    Returns mean, 95% CI, 90% CI (for TOST), sign-flip p value and d_z."""
    c, inv = np.unique(clusters, return_inverse=True)
    s, m = np.bincount(inv, diff), np.bincount(inv)
    pick = rng.integers(0, len(c), (n, len(c)))
    boot = s[pick].sum(1) / m[pick].sum(1)
    obs = diff.mean()
    flips = rng.choice([-1.0, 1.0], (n, len(c))) @ s / len(diff)
    p = (1 + (np.abs(flips) >= abs(obs) - 1e-12).sum()) / (n + 1)
    lo, hi, l90, h90 = np.percentile(boot, [2.5, 97.5, 5, 95])
    sd = diff.std(ddof=1)
    return dict(diff=obs, ci_low=lo, ci_high=hi, ci90_low=l90, ci90_high=h90, p=p, d_z=obs / sd if sd else 0.0, n=len(diff), clusters=len(c))


def holm(p):
    p = np.asarray(p)
    o, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        out[i] = min(run, 1.0)
    return out


def run(cfg, log=print):
    out, B, n = Path(cfg["paths"]["results"]), cfg["primary_budget"], cfg["bootstrap"]
    ret, ans, gen, idx = load(out)
    rng = np.random.default_rng(0)
    group = {c["name"]: c["group"] for c in plan(cfg)}
    for t in (ret, ans, gen):
        if len(t):
            t["key"] = t.dataset + "|" + t.qid
            t["cluster"] = t.dataset + "|" + t.doc.astype(str)

    # ---- results.csv: one row per configuration / dataset / retriever / budget
    k = ["config", "dataset", "retriever", "budget"]
    r = ret.groupby(k)[["cov", "sent_cov", "intact", "ans_hit", "severed", "severed_sent", "pieces"]].mean()
    a = ans.groupby(k)[["f1", "em"]].mean()
    res = r.join(a, how="outer").reset_index()
    res.insert(1, "group", res.config.map(group).fillna("oracle"))
    res.loc[~res.dataset.map(lambda d: D.ANSWERED[d]), "ans_hit"] = np.nan
    res.to_csv(out / "results.csv", index=False)

    # ---- question-by-configuration matrices at the primary setting
    A = ans[(ans.retriever == "dense") & (ans.budget == B)].pivot(index="key", columns="config", values="f1")
    R = ret[(ret.retriever == "dense") & (ret.budget == B)].pivot(index="key", columns="config", values="cov")
    clus = ret.drop_duplicates("key").set_index("key").cluster
    for M in (A, R):
        for s in STRUCT:
            M[f"placebo-{s}"] = M[[c for c in M if c.startswith(f"placebo-{s}-s")]].mean(axis=1)

    def ci(v, keys):
        c, inv = np.unique(clus[keys].values, return_inverse=True)
        s, m = np.bincount(inv, v), np.bincount(inv)
        pick = rng.integers(0, len(c), (n, len(c)))
        return np.percentile(s[pick].sum(1) / m[pick].sum(1), [2.5, 97.5])

    rows = []
    for M, met in ((A, "f1"), (R, "coverage")):
        for ds in [*sorted({x.split("|")[0] for x in M.index}), "all"]:
            sub = M if ds == "all" else M[M.index.str.startswith(ds + "|")]
            for c in CORE + [f"placebo-{s}" for s in STRUCT]:
                lo, hi = ci(sub[c].values, sub.index)
                seeds = [x for x in M if x.startswith(c + "-s") and c.startswith("placebo")]
                rows.append(dict(metric=met, dataset=ds, config=c, mean=sub[c].mean(), ci_low=lo, ci_high=hi,
                                 sd_over_seeds=sub[seeds].mean().std(ddof=1) if seeds else np.nan, n=len(sub)))
    pd.DataFrame(rows).to_csv(out / "summary_results.csv", index=False)

    # ---- tests: total = length effect + placement effect
    fam = {"total (strategy - fixed)": [(s, "fixed") for s in CORE[1:]],
           "placement (strategy - placebo)": [(s, f"placebo-{s}") for s in STRUCT],
           "length (placebo - fixed)": [(f"placebo-{s}", "fixed") for s in STRUCT],
           # not planned in advance; reported as exploratory
           "exploratory": [("semantic", "paragraph"), ("semantic", "recursive"), ("parentchild", "paragraph")]
                          + ([("fixed-T64", "fixed"), ("recursive-T64", "fixed-T64"), ("sentence-T64", "fixed-T64")] if 64 in cfg["size_sweep"] else [])}
    rows = []
    for M, met in ((A, "f1"), (R, "coverage")):
        for ds in [*sorted({x.split("|")[0] for x in M.index}), "all"]:
            sub = M if ds == "all" else M[M.index.str.startswith(ds + "|")]
            for f, pairs in fam.items():
                part = [dict(metric=met, dataset=ds, family=f, a=x, b=y, **test((sub[x] - sub[y]).values, clus[sub.index].values, n, rng)) for x, y in pairs]
                for q, h in zip(part, holm([q["p"] for q in part])):
                    q["p_holm"] = h
                    m = cfg["equivalence_margin"]
                    q["equivalent"] = bool(q["ci90_low"] > -m and q["ci90_high"] < m)
                rows += part
    # placement and length effects on coverage under each retriever, all datasets
    for rn in ("dense", "bm25", "hybrid"):
        M = ret[(ret.retriever == rn) & (ret.budget == B)].pivot(index="key", columns="config", values="cov")
        for s in STRUCT:
            M[f"placebo-{s}"] = M[[c for c in M if c.startswith(f"placebo-{s}-s")]].mean(axis=1)
        for f, pairs in fam.items():
            part = [dict(metric=f"coverage[{rn}]", dataset="all", family=f, a=x, b=y, **test((M[x] - M[y]).values, clus[M.index].values, n, rng)) for x, y in pairs]
            for q, h in zip(part, holm([q["p"] for q in part])):
                m = cfg["equivalence_margin"]
                q["p_holm"], q["equivalent"] = h, bool(q["ci90_low"] > -m and q["ci90_high"] < m)
            rows += part
    if len(gen):
        G = gen.pivot(index="key", columns="config", values="f1")
        H = gen.pivot(index="key", columns="config", values="contains")
        for M, met in ((G, "generator_f1"), (H, "generator_contains")):
            pairs = [(x, "fixed") for x in STRUCT if x in M] + [(x, f"placebo-{x}-s0") for x in STRUCT if f"placebo-{x}-s0" in M]
            part = [dict(metric=met, dataset="all", family="generator", a=x, b=y, **test((M[x] - M[y]).values, clus[M.index].values, n, rng)) for x, y in pairs]
            for q, h in zip(part, holm([q["p"] for q in part])):
                q["p_holm"], q["equivalent"] = h, False
            rows += part
        g = gen.groupby(["config", "dataset"])[["f1", "em", "contains"]].mean().reset_index()
        g2 = gen.groupby("config")[["f1", "em", "contains"]].mean().reset_index()
        g2["dataset"] = "all"
        pd.concat([g, g2]).to_csv(out / "generator_results.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "statistical_tests.csv", index=False)

    # ---- ablations
    rows = []
    prim = res[(res.retriever == "dense") & (res.budget == B)]
    for c in plan(cfg):
        if c["group"] in ("size", "overlap", "semantic") or c["name"] in ("fixed", "sentence", "recursive", "overlap", "semantic"):
            p = prim[prim.config == c["name"]]
            i = idx[idx.config == c["name"]]
            for study, ok, val in (("chunk size", c["base"] in ("fixed", "sentence", "recursive"), c["T"]),
                                   ("overlap", c["base"] in ("overlap", "fixed") and c["T"] == cfg["target_tokens"], c.get("overlap", .2) if c["base"] == "overlap" else 0),
                                   ("semantic percentile", c["base"] == "semantic", c.get("percentile", cfg["semantic_percentile"]))):
                if ok:
                    for _, q in p.iterrows():
                        rows.append(dict(study=study, strategy=c["base"], value=val, dataset=q.dataset, f1=q.f1, em=q.em, coverage=q["cov"],
                                         severed=q.severed, embedded_tokens=int(i[i.dataset == q.dataset].embedded_tokens.iloc[0])))
    for study, sel in (("context budget", res[(res.retriever == "dense") & res.config.isin(CORE)]), ("retriever", res[(res.budget == B) & res.config.isin(CORE)])):
        for _, q in sel.iterrows():
            rows.append(dict(study=study, strategy=q.config, value=q.budget if study == "context budget" else q.retriever, dataset=q.dataset, f1=q.f1, em=q.em, coverage=q["cov"], severed=q.severed))
    pd.DataFrame(rows).to_csv(out / "ablation_results.csv", index=False)

    # ---- share of variance between configuration means (coverage, main effects)
    grid = res[res.config.isin(CORE + [f"{s}-T{t}" for s in ("fixed", "sentence", "recursive") for t in cfg["size_sweep"]])].copy()
    grid["T"] = grid.config.str.extract(r"-T(\d+)")[0].fillna(cfg["target_tokens"]).astype(int)
    grid["strategy"] = grid.config.str.replace(r"-T\d+", "", regex=True)
    full = grid[grid.strategy.isin(["fixed", "sentence", "recursive"])]
    tot, rows = ((full["cov"] - full["cov"].mean()) ** 2).sum(), []
    for f in ("dataset", "retriever", "budget", "T", "strategy"):
        m = full.groupby(f)["cov"].transform("mean")
        rows.append(dict(factor=f, levels=full[f].nunique(), eta2=((m - full["cov"].mean()) ** 2).sum() / tot))
    rows.append(dict(factor="interactions", levels=np.nan, eta2=1 - sum(x["eta2"] for x in rows)))
    pd.DataFrame(rows).to_csv(out / "variance_shares.csv", index=False)

    # ---- where answers are lost (exclusive stages, evidence span level)
    m = ret[(ret.retriever == "dense") & (ret.budget == B)].merge(ans[(ans.retriever == "dense") & (ans.budget == B)][["config", "key", "f1"]], on=["config", "key"])
    ok = m.f1 >= .5
    m["stage"] = np.select([ok, m.severed == 1, m.intact == 0], ["answered", "severed by a cut", "not retrieved"], "reader failure")
    m["unit"] = m.config.str.replace(r"-s\d$", "", regex=True)
    m = m[m.unit.isin(CORE + [f"placebo-{s}" for s in STRUCT])]
    t = m.groupby(["dataset", "unit"]).stage.value_counts(normalize=True).unstack(fill_value=0).reset_index()
    t.to_csv(out / "loss_stages.csv", index=False)

    # ---- boundary damage: observed against the random-boundary law
    tk = Tokenizer.from_file(str(Path(cfg["paths"]["models"]) / "bge" / "tokenizer.json"))
    rows = []
    for ds in ("squad", "covidqa", "cuad"):
        docs, qs = D.load(ds, cfg, tk)
        nt = lambda d, s: int(np.searchsorted(d.start, s[1]) - np.searchsorted(d.end, s[0], "right"))
        e1 = np.array([min(nt(docs[q.doc], s) for s in q.spans) for q in qs])
        e2 = np.array([min(nt(docs[q.doc], evidence_sentence(docs[q.doc], s)) for s in q.spans) for q in qs])
        for c in idx.config.unique():
            if c.startswith("overlap"):
                continue
            L = idx[(idx.config == c) & (idx.dataset == ds)].mean_len.iloc[0]
            if c == "parentchild":
                continue
            o = ret[(ret.config == c) & (ret.dataset == ds) & (ret.retriever == "dense") & (ret.budget == B)]
            for unit, e, col in (("answer span", e1, "severed"), ("evidence sentence", e2, "severed_sent")):
                pred = np.minimum(1, (e - 1).clip(0) / L).mean()
                rows.append(dict(config=c, group=group[c], dataset=ds, unit=unit, mean_chunk_len=L, evidence_tokens=np.mean(e), expected=pred, observed=o[col].mean(),
                                 protection=1 - o[col].mean() / pred if pred else np.nan))
    pd.DataFrame(rows).to_csv(out / "boundary_law.csv", index=False)

    # ---- cost
    c = idx[idx.config.isin(CORE)].groupby("config").agg(chunks=("chunks", "sum"), embedded_tokens=("embedded_tokens", "sum"), chunk_s=("chunk_s", "sum"),
        embed_s=("embed_s", "sum"), sentence_embed_s=("sentence_embed_s", "sum"), index_mb=("index_mb", "sum")).reindex(CORE)
    c["mean_len"] = c.embedded_tokens / c.chunks
    # vectors are cached between configurations, so embed_s is not comparable; use token counts
    c["encoder_tokens"] = c.embedded_tokens * np.where(c.index == "semantic", 2, 1)
    c = c.rename(columns={"embed_s": "embed_s_partly_cached"})
    c["f1"] = A[CORE].mean()
    c["coverage"] = R[CORE].mean()
    c.reset_index().to_csv(out / "cost.csv", index=False)
    log("analysis written to " + str(out))
