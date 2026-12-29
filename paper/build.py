"""Builds the manuscript from part1.md + part2.md. Every number in << >> is read from the result files."""
import re, subprocess, sys
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from refs import R
def fix_order(D):
    """Put a few elements where the Word schema expects them."""
    for pr in D.element.body.iter(qn("w:pPr")):
        z = pr.find(qn("w:pStyle"))
        if z is not None: pr.remove(z); pr.insert(0, z)
    for m in D.element.body.iter(qn("w:pgMar")):
        for a in ("header", "footer"): m.set(qn("w:" + a), "708")
    e = D.settings.element; z = e.find(qn("w:zoom"))
    if z is not None: e.remove(z); e.insert(0, z)
P = Path(__file__).parent; RES = Path(sys.argv[1]) if len(sys.argv) > 1 else P.parent / "results"
OUT = P / "Chunking_Matters_Manuscript.docx"
rd = lambda n: pd.read_csv(RES / f"{n}.csv")
T, S, AB, L, W, V, C, DS, RS = map(rd, ("statistical_tests", "summary_results", "ablation_results", "boundary_law", "loss_stages", "variance_shares", "cost", "dataset_stats", "results"))
O = pd.read_csv(RES / "per_question/oracle.answers.csv.gz")
FAM = {k.split()[0]: k for k in T.family.unique()}
NAMES = {"fixed": "Fixed", "overlap": "Fixed + 20% overlap", "sentence": "Sentence packing", "recursive": "Recursive", "paragraph": "Paragraph", "semantic": "Semantic", "parentchild": "Parent–child"}
f1 = lambda v: f"{v + 0.0:.1f}".replace("-0.0", "0.0").replace("-", "−")
p3 = lambda v: "<0.001" if v < .001 else f"{v:.3f}"
def row(m, d, fam, a):
    a = f"placebo-{a}" if fam == "length" else a
    q = T[(T.metric == m) & (T.dataset == d) & (T.family == FAM[fam]) & (T.a == a)]
    if fam == "generator": q = q[q.b == "fixed"]
    assert len(q) == 1, (m, d, fam, a); return q.iloc[0]
ci = lambda q: f"95% CI {f1(100*q.ci_low)} to {f1(100*q.ci_high)}"
def d(m, ds, fam, a): q = row(m, ds, fam, a); return f"{f1(100*q['diff'])} points ({ci(q)})"
def n(m, ds, fam, a): return f1(100 * row(m, ds, fam, a)["diff"])
def ph(m, ds, fam, a): return p3(row(m, ds, fam, a).p_holm)
def x(m, a, b, words=1):
    q = T[(T.metric == m) & (T.dataset == "all") & (T.family == "exploratory") & (T.a == a) & (T.b == b)].iloc[0]
    v = 100 * q["diff"]; w = "" if not words else (" higher" if v > 0 else " lower")
    lo, hi = (100*q.ci_low, 100*q.ci_high) if not words or v > 0 else (-100*q.ci_high, -100*q.ci_low)
    return f"{f1(abs(v) if words else v)} points{w} (95% CI {f1(lo)} to {f1(hi)})"
def orc(ds, k): return f"{O[O.dataset == ds][k].mean():.3f}"
def bl(c, ds, u, k):
    q = L[(L.dataset == ds) & (L.unit == u) & (L.config.str.replace(r"-s\d$", "", regex=True) == c)][["expected", "observed"]].mean()
    return f"{1-q.observed/q.expected:.2f}" if k == "protection" else f1(100 * q[k])
def ls(ds, u, k): return f1(100 * W[(W.dataset == ds) & (W.unit == u)][k].iloc[0])
def pf0(c, r="dense", B=512): return RS[(RS.config == c) & (RS.retriever == r) & (RS.budget == B)].f1.mean()
def pf(c, r): return f"{pf0(c, r):.3f}"
def dif(a, b, r): return f1(100 * (pf0(a, r) - pf0(b, r)))
def bud(c, B): return f1(100 * (pf0(c, "dense", int(B)) - pf0("fixed", "dense", int(B))))
def eta(f): return f1(100 * V[V.factor == f].eta2.iloc[0])
def ab(st, s, v, ds, k): return f"{AB[(AB.study == st) & (AB.strategy == s) & (pd.to_numeric(AB.value, errors='coerce') == float(v)) & (AB.dataset == ds)][k].iloc[0]:.3f}"
def sdmax(): return f1(100 * S[(S.metric == "f1") & (S.dataset != "all")].sd_over_seeds.max())
RES2 = P.parent / "results_repeat"
T2 = pd.read_csv(RES2 / "statistical_tests.csv"); RS2 = pd.read_csv(RES2 / "results.csv")
def row2(m, ds, fam, a):
    a = f"placebo-{a}" if fam == "length" else a
    q = T2[(T2.metric == m) & (T2.dataset == ds) & (T2.family == FAM[fam]) & (T2.a == a)]
    return (q[q.b == "fixed"] if fam == "generator" else q).iloc[0]
def n2(*k): return f1(100 * row2(*k)["diff"])
def ph2(*k): return p3(row2(*k).p_holm)
def repmax():
    k = lambda X: X[(X.retriever == "dense") & (X.budget == 512) & X.config.isin(NAMES)].groupby("config").f1.mean()
    return f1(100 * (k(RS) - k(RS2)).abs().max())
def same():
    a = b = 0
    for p in (RES / "per_question").glob("*.answers.csv.gz"):
        k = ["config", "dataset", "qid", "retriever", "budget"]
        z = pd.read_csv(p, dtype={"qid": str}).merge(pd.read_csv(RES2 / "per_question" / p.name, dtype={"qid": str}), on=k)
        a += (z.pred_x == z.pred_y).sum(); b += len(z)
    return f1(100 * a / b)
GEN = (RES / "generator_results.csv").exists()
if GEN:
    G = rd("generator_results")
    def g(c, k, ds="all"): return f"{G[(G.config == c) & (G.dataset == ds)][k].iloc[0]:.3f}"
    def gt(k, a, b):
        q = T[(T.metric == k) & (T.a == a) & (T.b == b)].iloc[0]; return f"{f1(100*q['diff'])} points ({ci(q)}, $p_{{Holm}}$ = {p3(q.p_holm)})"
def sub(a, b_):
    """BERT reader on the questions used for the generator."""
    sys.path.insert(0, str(P.parent / "src")); import numpy as np; from chunkrag.analysis import test
    k = pd.read_csv(RES / f"per_question/{a}.generator.csv.gz", dtype={"qid": str})[["dataset", "qid"]]
    z = []
    for c in (a, b_):
        q = pd.read_csv(RES / f"per_question/{c}.answers.csv.gz", dtype={"qid": str}); q = q[(q.retriever == "dense") & (q.budget == 512)]
        z.append(k.merge(q, on=["dataset", "qid"]))
    assert len(z[0]) == len(z[1]) == len(k)
    q = test((z[0].f1 - z[1].f1).values, (z[0].dataset + z[0].doc.astype(str)).values, 10000, np.random.default_rng(0)); return f"{f1(100*q['diff'])} points (95% CI {f1(100*q['ci_low'])} to {f1(100*q['ci_high'])})"
md = (P / "part1.md").read_text() + "\n" + (P / "part2.md").read_text()
md = md.replace("GENERATOR\n", ((P / "generator.md").read_text() if GEN else "[PLACEHOLDER: generator results]\n"))
md = re.sub(r"<<(.*?)>>", lambda m: str(eval(m[1])), md)
order = []
def cite(m):
    ks = [k.strip().lstrip("@") for k in m[1].split(";")]
    for k in ks:
        assert k in R, k
        if k not in order: order.append(k)
    return "[" + ", ".join(str(i) for i in sorted(order.index(k) + 1 for k in ks)) + "]"
# ---------- tables
def pipe(h, rows): return "\n".join(["| " + " | ".join(h) + " |", "|" + "|".join("---" for _ in h) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])
def b(vals, fmt="{:.3f}"):
    m = max(v for v in vals if v == v); return [("**" + fmt.format(v) + "**") if v == m else ("–" if v != v else fmt.format(v)) for v in vals]
def tab_lit():
    r = [("Qu et al. [@qu]", "Fixed, two kinds of semantic", "Yes", "n.s.", "n.s.", "n.s."),
         ("Zhao et al. [@moc]", "Fixed, rule-based, semantic, LLM-based", "Yes", "Mean only", "No (top 5 or 8)", "No"),
         ("Merola and Singh [@merola]", "Fixed, semantic, late, contextual", "In part, no scores", "No", "n.s.", "No"),
         ("Bennani and Moslonka [@bennani]", "Token, sentence, semantic, code", "Yes", "No", "Yes", "No"),
         ("Shaukat et al. [@shaukat]", "36 methods in six families", "No", "No", "No (top 5)", "No"),
         ("Chauhan and Hegde [@chauhan]", "Fixed, overlap, structure, semantic", "Yes, 200 questions", "No", "No (top 5)", "No"),
         ("Caspari et al. [@caspari]", "Eight, from token to late chunking", "No", "No", "Partly", "No"),
         ("Kuehlkamp et al. [@kuehl]", "Fixed, section-based, with context or headings", "No", "Mean only", "Yes, for coverage", "Headings, not cuts"),
         ("This study", "Seven, four with placebo", "Yes, two readers", "Full set of lengths", "Yes, exact", "Yes, five seeds")]
    return "Closest comparisons of chunking strategies.", pipe(["Study", "Strategies", "Answers scored", "Lengths matched", "Equal context tokens", "Random-cut control"], r), "n.s.: not stated in the abstract, which is the part we could read. “No” means that the paper does not report it."
def tab_data():
    nm = {"squad": ("SQuAD-Long", "Wikipedia"), "covidqa": ("COVID-QA", "Scientific articles"), "cuad": ("CUAD (sample)", "Contracts")}
    r = [(nm[q.dataset][0], nm[q.dataset][1], q.documents, f"{q.tokens:,}", f"{int(q.median_doc_tokens):,}", q.questions, f"{q.median_answer_tokens:g}", q.scope, "F1, coverage" if q.answers_scored else "coverage") for q in DS.itertuples()]
    return "Data used in the experiments. Token counts are BERT word pieces.", pipe(["Data set", "Type", "Docs", "Tokens", "Median doc length", "Questions", "Median answer length", "Search scope", "Scored"], r), ""
def tab_main():
    c = list(NAMES); g_ = lambda ds, k: [RS[(RS.config == s) & (RS.dataset == ds) & (RS.retriever == "dense") & (RS.budget == 512)][k].iloc[0] for s in c]
    cols = [b(g_("squad", "f1")), b(g_("squad", "em")), b(g_("covidqa", "f1")), b(g_("covidqa", "em")), b(g_("squad", "cov")), b(g_("covidqa", "cov")), b(g_("cuad", "cov"))]
    CC = C.set_index("config")
    r = [[NAMES[s], f"{CC.loc[s].mean_len:.0f}", f"{CC.loc[s].encoder_tokens/1e6:.2f}"] + [k[i] for k in cols] for i, s in enumerate(c)]
    return "Main results at T = 256, B = 512 with dense retrieval. Best value per column in bold.", pipe(["Strategy", "Mean chunk length", "Tokens encoded (M)", "SQuAD F1", "SQuAD EM", "COVID F1", "COVID EM", "SQuAD cov.", "COVID cov.", "CUAD cov."], r), "Mean chunk length is for the indexed units, so parent–child shows its child chunks. Tokens encoded counts the sentence pass that semantic chunking needs in addition to the index."
def tab_decomp():
    r = []
    for m, lab in (("f1", "F1, dense"), ("coverage", "Coverage, dense"), ("coverage[bm25]", "Coverage, BM25")):
        for s in ("sentence", "recursive", "paragraph", "semantic"):
            z = []
            for f in ("total", "length", "placement"):
                q = row(m, "all", f, s); z += [f"{f1(100*q['diff'])} [{f1(100*q.ci_low)}, {f1(100*q.ci_high)}]" + ("*" if q.p_holm < .05 else "") + ("=" if q.equivalent else "")]
            r.append([lab, NAMES[s]] + z + [f"{row(m,'all','placement',s).d_z:.2f}"])
    return "Gain over fixed-size chunking split into length and placement effects, in points, with 95% confidence intervals.", pipe(["Measure", "Strategy", "Total", "Length effect", "Placement effect", "d_z, placement"], r), "\\* Holm-corrected p < 0.05. = equal to zero within ±2 points by the equivalence test. F1 is pooled over 1,000 questions from 195 documents, coverage over 1,411 questions from 225 documents."
def tab_abl():
    r = []
    for t in ("64", "128", "256", "510"):
        q = AB[(AB.study == "chunk size") & (pd.to_numeric(AB.value, errors='coerce') == float(t))]
        v = lambda s, ds, k: f"{q[(q.strategy == s) & (q.dataset == ds)][k].iloc[0]:.3f}"
        r.append([t] + [v(s, ds, k) for ds, k in (("squad", "f1"), ("covidqa", "f1"), ("cuad", "coverage")) for s in ("fixed", "sentence", "recursive")])
    return "Effect of the chunk limit T at B = 512 with dense retrieval. Fix = fixed, Sen = sentence packing, Rec = recursive.", pipe(["T", "SQuAD F1 Fix", "SQuAD F1 Sen", "SQuAD F1 Rec", "COVID F1 Fix", "COVID F1 Sen", "COVID F1 Rec", "CUAD cov. Fix", "CUAD cov. Sen", "CUAD cov. Rec"], r), ""
def tab_gen():
    r = [[{"oracle": "Gold window (ceiling)", "placebo-paragraph-s0": "Placebo of paragraph", "placebo-semantic-s0": "Placebo of semantic"}.get(c, NAMES.get(c)), g(c, "f1", "squad"), g(c, "contains", "squad"), g(c, "f1", "covidqa"), g(c, "contains", "covidqa"), g(c, "f1"), g(c, "contains")] for c in ("fixed", "sentence", "recursive", "paragraph", "semantic", "placebo-paragraph-s0", "placebo-semantic-s0", "oracle")]
    return "Generative reader (Qwen3-0.6B) on 100 questions per data set, B = 512, dense retrieval.", pipe(["Context from", "SQuAD F1", "SQuAD contains", "COVID F1", "COVID contains", "Both F1", "Both contains"], r), "Contains is the share of answers that include a gold answer as a phrase. One placebo seed."
def soft(m):
    """Plain text for simple inline maths, so it shows in every viewer; the rest stays native Word equations."""
    t = m[1]
    if "\\" in t.replace("\\le", "").replace("\\in", "").replace("\\{", "").replace("\\}", ""): return m[0]
    if re.search(r"[(){}_^]", t.replace("\\{", "").replace("\\}", "").replace("p_{Holm}", "").replace("d_z", "").replace("k_1", "")): return m[0]
    t = t.replace("p_{Holm}", "*p*~Holm~").replace("d_z", "*d*~z~").replace("k_1", "*k*~1~").replace("\\{", "{").replace("\\}", "}").replace("\\in", " ∈ ").replace("\\le", " ≤ ").replace(",", ", ")
    if not t.startswith("*"): t = re.sub(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", r"*\1*", t)
    return re.sub(r"\s*=\s*", " = ", t)
md = re.sub(r"(?<!\$)\$([^$\n]+?)\$(?!\$)", soft, md)
nt = [0]; nfig = [0]; notes = []
def table(m):
    nt[0] += 1; cap, body, note = globals()["tab_" + m[1]]()
    return f"\n::: {{custom-style=\"TabCap\"}}\n**Table {nt[0]}.** {cap}\n:::\n\n{body}\n\n" + (f"::: {{custom-style=\"TabNote\"}}\n{note}\n:::\n" if note else "")
def figure(m):
    nfig[0] += 1; return f"\n::: {{custom-style=\"FigP\"}}\n![]({RES/'figures'/(m[1]+'.png')}){{width=16cm}}\n:::\n\n::: {{custom-style=\"FigCap\"}}\n**Figure {nfig[0]}.** {m[2]}\n:::\n"
md = re.sub(r"^TABLE:(\w+)$", table, md, flags=re.M); md = re.sub(r"^FIGURE:(\w+)\|(.*)$", figure, md, flags=re.M)
md = re.sub(r"\[(@[\w; @]+)\]", cite, md)
md = re.sub(r"\$\$(.*?)\$\$ \{#eq(\d)\}", lambda m: f"$${m[1]}\\qquad({m[2]})$$", md, flags=re.S)
algo = """::: {custom-style="Algo"}
**Algorithm 1.** Length-matched placebo for one strategy\n
Input: documents D, strategy s, seeds K, limit T, budget B, retriever R, reader G\n
1:  for each seed k in K do\n
2:      for each document d in D do\n
3:          (ℓ₁, …, ℓₙ) ← chunk lengths of s(d, T)\n
4:          π ← random permutation of 1…n drawn with seed k\n
5:          cut d after ℓπ(1), ℓπ(1)+ℓπ(2), … tokens; move each cut back to a word start\n
6:      build the index from the new chunks\n
7:      for each question q: context ← fill(R(q), B); score_k(q) ← F1(G(q, context))\n
8:  placement effect ← mean over q of [score of s − mean over k of score_k]\n
9:  length effect ← mean over q of [mean over k of score_k − score of fixed-size chunking]\n
:::
"""
md = md.replace("ALGORITHM\n", algo)
h = [0, 0]
def head(m):
    t = m[2]
    if t in ("Declarations",): return f"{m[1]} {t}"
    if len(m[1]) == 1: h[0] += 1; h[1] = 0; return f"# {h[0]} {t}"
    h[1] += 1; return f"## {h[0]}.{h[1]} {t}"
md = re.sub(r"^(#{1,2}) (.*)$", head, md, flags=re.M)
abstract = (P / "abstract.md").read_text(); abstract = re.sub(r"<<(.*?)>>", lambda m: str(eval(m[1])), abstract)
front = f"""::: {{custom-style="Title"}}
Chunking Matters: An Empirical Study of Document Segmentation Strategies and Their Impact on RAG Answer Quality
:::

::: {{custom-style="Author"}}
Vipin Kumar^1,\\*^, Ankit Verma^2^
:::

::: {{custom-style="Affil"}}
^1^ Department of Computer Applications, Krishna Institute of Engineering & Technology (KIET), Ghaziabad, Delhi-NCR, Uttar Pradesh, India. Email: geniusvipin@gmail.com. ORCID: 0000-0002-1056-8770

^2^ Department of Computer Applications, Krishna Institute of Engineering & Technology (KIET), Ghaziabad, Delhi-NCR, Uttar Pradesh, India. Email: ankit.mca4u@gmail.com. ORCID: 0000-0003-3715-8613

^\\*^ Corresponding author: Vipin Kumar (geniusvipin@gmail.com)
:::

::: {{custom-style="AbsHead"}}
Abstract
:::

{abstract}

**Keywords:** retrieval-augmented generation; document chunking; text segmentation; dense retrieval; question answering; permutation control

"""
unused = [k for k in R if k not in order]; assert not unused, unused
refs = "\n# References\n\n" + "\n\n".join(f"::: {{custom-style=\"Ref\"}}\n\\[{i+1}\\] {R[k][0]} {R[k][1]}" + (" [VERIFY]" if "VERIFY" in R[k][3] else "") + "\n:::" for i, k in enumerate(order))
full = front + md + refs
(P / "manuscript.md").write_text(full)
subprocess.run(["pandoc", "-f", "markdown+pipe_tables+fenced_divs", str(P / "manuscript.md"), "-o", str(OUT)], check=True)
# ---------- styling
D = Document(OUT); st = D.styles
sec = D.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for s_ in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(sec, s_, Cm(2.5))
def style(name, size, bold=None, italic=None, before=0, after=6, align=None, line=None, font="Times New Roman", keep=None, left=None, hang=None):
    s = next(z for z in st if z.element.name_val.lower() == name.lower()); s.font.name, s.font.size = font, Pt(size); rp = s.element.get_or_add_rPr(); rf = rp.find(qn("w:rFonts"))
    for a in list(rf.attrib): del rf.attrib[a]
    for a in ("ascii", "hAnsi", "cs", "eastAsia"): rf.set(qn("w:" + a), font)
    s.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None: s.font.bold = bold
    if italic is not None: s.font.italic = italic
    f = s.paragraph_format; f.space_before, f.space_after = Pt(before), Pt(after)
    if align is not None: f.alignment = align
    if line: f.line_spacing = line
    if keep is not None: f.keep_with_next = keep
    if left is not None: f.left_indent = Cm(left)
    if hang is not None: f.first_line_indent = Cm(-hang)
J, CE, LE = WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT
style("Normal", 11)
for nme in ("Body Text", "First Paragraph"): style(nme, 11, after=7, align=J, line=1.25)
style("Compact", 11, after=3, line=1.2)
style("Title", 17, bold=True, after=10, align=CE); style("Author", 12, after=2, align=CE); style("Affil", 10, after=3, align=CE)
style("AbsHead", 12, bold=True, before=10, after=4, keep=True)
style("Heading 1", 13.5, bold=True, before=16, after=6, keep=True); style("Heading 2", 11.5, bold=True, before=11, after=4, keep=True)
style("TabCap", 9.5, before=10, after=4, keep=True, align=LE); style("TabNote", 8.5, before=3, after=12, align=LE)
style("FigP", 10, before=8, after=3, align=CE, keep=True); style("FigCap", 9.5, after=12, align=J)
style("Algo", 9.5, after=1, align=LE, left=.3); style("Ref", 9.5, after=3, left=.9, hang=.9, align=LE)
def edge(pr, tag, sides, sz=8):
    e = OxmlElement(tag)
    for s_ in sides: q = OxmlElement(f"w:{s_}"); q.set(qn("w:val"), "single"); q.set(qn("w:sz"), str(sz)); q.set(qn("w:space"), "1"); q.set(qn("w:color"), "000000"); e.append(q)
    pr.append(e)
al = [p for p in D.paragraphs if p.style.name == "Algo"]
al[0].paragraph_format.space_before = Pt(8); al[-1].paragraph_format.space_after = Pt(10)
for i, p in enumerate(al):
    pr = p._p.get_or_add_pPr(); e = OxmlElement("w:pBdr")
    for s_ in ["top"] * (i == 0) + ["bottom"] * (i in (0, len(al) - 1)):
        q = OxmlElement(f"w:{s_}"); [q.set(qn("w:" + a), v) for a, v in (("val", "single"), ("sz", "6"), ("space", "2"), ("color", "000000"))]; e.append(q)
    if len(e): pr.insert_element_before(e, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:spacing", "w:ind", "w:jc", "w:rPr")
    if i < len(al) - 1: p.paragraph_format.keep_with_next = True
WID = {1: [3.3, 3.8, 2.3, 2.2, 2.2, 2.2], 2: [2.2, 2.1, 1.0, 1.6, 1.8, 1.7, 1.7, 1.8, 2.1], 3: [2.6, 1.5, 1.6] + [1.47] * 7, 4: [2.3, 2.4, 3.2, 3.2, 3.2, 1.7], 5: [1.0] + [1.67] * 9, 6: [4.0] + [2.0] * 6}
gi = 4 if False else None
for ti, t in enumerate(D.tables, 1):
    key = ti
    first = t.rows[0].cells[0].text
    key = {"Study": 1, "Data set": 2, "Strategy": 3, "Measure": 4, "T": 5, "Context from": 6}[first]
    w = WID[key]; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    pr = t._tbl.tblPr
    for c in pr.findall(qn("w:tblW")): pr.remove(c)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(w) * 567))); tw.set(qn("w:type"), "dxa"); pr.append(tw)
    for gc, wi in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), w): gc.set(qn("w:w"), str(int(wi * 567)))
    for ri, r_ in enumerate(t.rows):
        trp = r_._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trp.append(cs)
        if ri == 0 and trp.find(qn("w:tblHeader")) is None: trp.append(OxmlElement("w:tblHeader"))
        for ci_, c in enumerate(r_.cells):
            c.width = Cm(w[ci_]); tp = c._tc.get_or_add_tcPr()
            for o in tp.findall(qn("w:tcBorders")): tp.remove(o)
            sides = (["top", "bottom"] if ri == 0 else []) + (["bottom"] if ri == len(t.rows) - 1 else [])
            if sides: edge(tp, "w:tcBorders", sides)
            for p in c.paragraphs:
                num = ci_ > 0 and key in (3, 5, 6) or key == 2 and ci_ in (2, 3, 4, 5, 6)
                p.alignment = CE if num else LE; p.paragraph_format.space_after = Pt(2); p.paragraph_format.space_before = Pt(2); p.paragraph_format.line_spacing = 1.0
                if ri < len(t.rows) - 1: p.paragraph_format.keep_with_next = True
                for r2 in p.runs: r2.font.size = Pt(8.5); r2.font.bold = True if ri == 0 else r2.font.bold
f = sec.footer.paragraphs[0]; f.alignment = CE
for ty, tx in (("begin", None), (None, "PAGE"), ("end", None)):
    r_ = f.add_run(); e = OxmlElement("w:fldChar" if ty else "w:instrText")
    if ty: e.set(qn("w:fldCharType"), ty)
    else: e.text = tx
    r_._r.append(e)
fix_order(D)
D.core_properties.title = "Chunking Matters"; D.core_properties.author = "Vipin Kumar; Ankit Verma"
D.save(OUT)
print("words", len(re.sub(r"[^\w ]", " ", re.sub(r"!\[.*?\)|\|.*\|", "", md)).split()), "refs", len(order), "tables", nt[0], "figures", nfig[0], "abstract words", len(abstract.split()))
pd.DataFrame([(i + 1, R[k][0], R[k][1], R[k][2], {"ACL": "Confirmed in the ACL Anthology record"}.get(R[k][3], R[k][3].replace("ACL;", "Confirmed in the ACL Anthology record;"))) for i, k in enumerate(order)], columns=["no", "reference", "link", "type", "verification"]).to_csv(P / "reference_verification.csv", index=False)
