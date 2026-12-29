::: {custom-style="Title"}
Chunking Matters: An Empirical Study of Document Segmentation Strategies and Their Impact on RAG Answer Quality
:::

::: {custom-style="Author"}
Vipin Kumar
:::

::: {custom-style="Affil"}
Department of MCA, KIET Deemed to be University, India

[AUTHOR TO CONFIRM: affiliation wording, e-mail, ORCID and any co-authors]
:::

::: {custom-style="AbsHead"}
Abstract
:::

Retrieval-augmented generation (RAG) systems cut long documents into chunks before search, and many ways of cutting have been proposed. Comparisons often disagree, partly because a new chunker changes two things at the same time: where the cuts are and how long the chunks are. We separate the two with a length-matched placebo. For each content-aware chunker, the placebo keeps the same chunk lengths but puts them in random order, so its cuts know nothing about the text. We tested seven strategies in 40 configurations on Wikipedia articles, scientific papers and commercial contracts, with three retrievers and exactly equal context for the reader. With dense retrieval, chunks of up to 256 tokens and an extractive reader, content-aware chunking raised answer F1 by 7.2 to 12.9 points over fixed-size chunking. About half of this gain came from chunk length alone. The rest came from the position of the cuts. Under BM25 the length part disappeared and the position part stayed. Cuts through the answer caused few errors; most lost answers were in chunks that were never retrieved. Semantic chunking was not better than simple paragraph splitting, and doubled the encoding work. With 64-token chunks, plain fixed-size splitting came within one F1 point of the structured methods. A small generative model gave gains in the same direction, but they were not significant, so the result should be tested on larger models. We suggest the placebo as a routine control for new chunking methods, and release code that runs without a dedicated GPU.


**Keywords:** retrieval-augmented generation; document chunking; text segmentation; dense retrieval; question answering; permutation control

# 1 Introduction

A language model can only answer from the text it is given. In retrieval-augmented generation (RAG) that text comes from a search over a document collection, and the found passages are placed in the prompt before the model writes its answer [1, 2]. Before any search can happen, someone has to decide what a passage is. Long documents are cut into chunks, each chunk gets a vector, and from then on the chunk is the only thing the system can find. If the cut falls in a bad place, no later step can repair it fully.

Most RAG toolkits offer a list of chunkers: fixed length, sentence based, recursive, paragraph based, semantic. Choosing between them is still largely guesswork, and published advice does not agree. Qu et al. [3] found that semantic chunking does not bring steady gains which would justify its cost. Wang et al. [4] and Duarte et al. [5] report clear gains from content-aware segments. Shaukat et al. [6] tested 36 methods and saw large gaps between them, while Chauhan and Hegde [7] found that chunking strategy explained only 0.9 to 2.0% of the variance in their retrieval scores.

We think part of this conflict comes from how the comparisons are set up. When one chunker is swapped for another, two things change at once. The cuts move to new places, and the lengths of the chunks change too. A paragraph chunker does not only cut at paragraph ends, it also makes many short chunks. Short chunks are easier for a dense retriever to match, and more of them fit into the prompt. So when paragraph chunking wins, we cannot say if it won because paragraphs are meaningful units or just because the chunks were smaller. The same doubt holds for semantic chunking. A second problem is the prompt itself. Many studies pass the top five chunks to the model whatever their size, so a strategy with longer chunks simply gives the reader more text.

This paper separates these effects. For every content-aware chunker we build a placebo: we take the chunk lengths it produced for a document, shuffle their order, and cut the same document again with the shuffled lengths. The placebo has the same number of chunks and the same length distribution, but its cuts know nothing about the content. If a chunker beats its own placebo, the position of its cuts is doing real work. If it only beats fixed-size chunking and not the placebo, the gain was about length. We also give every strategy exactly the same number of context tokens.

We ask four questions.

- **RQ1.** How much does the chunking strategy change answer quality when the context budget is equal?
- **RQ2.** How much of that change comes from where the cuts are, and how much from how long the chunks are?
- **RQ3.** At which stage is the answer lost: at the cut, in the search, or in the reading?
- **RQ4.** How far do the findings depend on the retriever, the chunk size, the context budget and the reader?

# 2 Related Work

## 2.1 Literature search

We searched for work from 2021 to 2026 on document segmentation for retrieval and RAG. The search string was: *("retrieval-augmented generation" OR RAG OR "dense retrieval") AND (chunking OR "document segmentation" OR "text segmentation" OR "retrieval granularity")*. Two routes were used. First, the string was applied to titles and abstracts in the open metadata files of the ACL Anthology (ACL, EMNLP, NAACL, EACL, COLING, TACL and Findings volumes, 2021 to 2026, as far as we could download them). This covered 30,639 records and returned 43 matches, which we screened by title and, for the closest ones, by abstract. Second, a general web search was used to find arXiv preprints, ACM and SciTePress proceedings, and journal articles. We kept studies that compare or propose segmentation methods for text retrieval or question answering. We left out work on images, speech and robot action chunking, and papers where chunking is only mentioned in passing. Scopus, Web of Science, IEEE Xplore, ScienceDirect and Google Scholar were not open to us as searchable databases, so this is a structured review and not a full PRISMA review, and we do not give a PRISMA flow count for the second route.

## 2.2 Retrieval-augmented generation and its passages

Lewis et al. [1] joined a dense retriever with a sequence-to-sequence generator and indexed Wikipedia in passages of fixed size. Dense passage retrieval [8] had used 100-word blocks, and this habit stayed. Fan et al. [2] review how the field grew after that. External text helps most where the model's own memory is weak, for example for less popular facts [9]. But more text is not always better. Models use evidence in the middle of a long prompt less well than evidence at the ends [10], and long input alone can hurt even when all the needed evidence is present [11]. These two results are the reason why we hold the context budget constant. Luan et al. [12] showed another limit that matters here: a vector of fixed size keeps less and less detail as the text behind it gets longer. Chunk length is therefore not a neutral setting for a dense retriever.

## 2.3 Methods for chunking

The idea of dividing text by topic is older than RAG. TextTiling [13] placed cuts where the vocabulary of neighbouring blocks changed. Semantic chunkers follow the same idea with sentence embeddings, and Max–Min chunking [14] is a recent example. Language models can also choose the cuts. LumberChunker [5] asks a model where the content starts to shift, MoC [15] trains small models to write the splitting rules, and PIC [4] groups sentences by their closeness to a document summary. HiChunk [16] keeps several levels of structure and merges them at search time. For source code, cAST [17] cuts along the syntax tree.

Other work changes the unit rather than the cut. Dense X Retrieval [18] indexes single propositions. Mix-of-Granularity [19] picks the chunk size per query, and FreeChunker [20] lets the search combine sentences freely. Late chunking [21] embeds the full document first and cuts afterwards, so each chunk vector carries some of the surrounding text. Landmark embedding [22] avoids chunks altogether.

## 2.4 Studies that compare chunkers

Table 1 lists the comparisons closest to ours. Qu et al. [3] tested semantic against fixed-size chunking on three tasks. Merola and Singh [23] compared late chunking and contextual retrieval. Bhat et al. [24] looked only at chunk size over several datasets. Wang et al. [25] included chunking in a wider search for good RAG settings. Bennani and Moslonka [26] varied method, size, overlap and context length on Natural Questions and found no benefit from overlap. Shaukat et al. [6] is the widest study in number of methods, but it stops at retrieval and gives no generated answers. Caspari et al. [27] add system cost and corpus size. Chauhan and Hegde [7] are nearest to our question. They noticed that structure-aware chunkers often add the heading to the chunk as well, and they separated this heading effect from the effect of the cut. They did not separate length.

HOPE [28] scores chunks without running a full RAG system. Hui et al. [29] show that re-cutting the same evidence can flip a model's choice, so segmentation matters even after search is finished. Banerjee et al. [30] argue that retrieval and not reading is the weak point of RAG on long text, which agrees with part of what we find.


::: {custom-style="TabCap"}
**Table 1.** Closest comparisons of chunking strategies.
:::

| Study | Strategies | Answers scored | Lengths matched | Equal context tokens | Random-cut control |
|---|---|---|---|---|---|
| Qu et al. [3] | Fixed, two kinds of semantic | Yes | n.s. | n.s. | No |
| Merola and Singh [23] | Fixed, semantic, late, contextual | Yes | n.s. | n.s. | No |
| Bennani and Moslonka [26] | Token, sentence, semantic, code | Yes | n.s. | Varied | No |
| Shaukat et al. [6] | 36 methods in six families | No | No | No (top 5) | No |
| Chauhan and Hegde [7] | Fixed, overlap, structure, semantic | Yes, 200 questions | No | No (top 5) | No |
| Caspari et al. [27] | Eight, from token to late chunking | No | No | Partly | No |
| This study | Seven, four with placebo | Yes, two readers | Yes, by placebo | Yes, exact | Yes, five seeds |

::: {custom-style="TabNote"}
n.s.: not stated in the parts we could read (abstract or excerpts). “No” in the last column means that no such control was reported in what we read.
:::


# 3 Research Gap and Contributions

From this reading we see four gaps.

1. **Cut position and chunk length are mixed together.** In none of the comparisons in Table 1 did we find a control which keeps the length distribution fixed while the cut positions are made random.
2. **Context is often not equal.** Passing a fixed number of chunks gives more text to strategies with longer chunks.
3. **Losses are not traced to a stage.** A wrong answer may come from a cut through the evidence, from a missed search, or from the reader. A single final score hides this.
4. **Small differences are reported without a test of equality.** Failing to find a significant difference is not proof that two chunkers are equal.

We take the first gap as the main one, since it affects how every other result is read. Gaps 2 to 4 are handled by the design around it. Our contributions are:

- **A length-matched placebo control for chunking studies.** It splits the gain of any chunker over fixed-size chunking into a length effect and a placement effect that add up exactly. It needs no model and works with any chunker.
- **A simple law for cut damage.** For cuts that ignore content, the chance that a piece of evidence is cut depends only on its length and on the mean chunk length. We test this law on data and use it to say how much damage a chunker avoids.
- **An end-to-end study with equal context.** Seven strategies, 40 configurations, three document types, three retrievers and two readers, with document-level resampling, Holm correction and equivalence tests.
- **Open code** that runs on an ordinary computer without a dedicated GPU, with question-level output for re-analysis.

What is new here is the control and what it shows, not another chunker. Randomised cuts have been used for a long time as a weak baseline in topic segmentation. As far as we know they have not been matched to the length profile of each chunker and carried through to answer quality in RAG.

# 4 Methodology

## 4.1 Problem setting

A document *d* is a sequence of $N_d$ tokens. A chunking strategy *s* returns cut positions $0=c_0<c_1<\dots<c_{n}=N_d$, which give chunks with lengths $\ell_i=c_i-c_{i-1}$ and $\ell_i\le T$. Let *R* be a retriever that orders all chunks for a question *q*, and let *B* be the context budget in tokens. The context is built from the ranked chunks in order until exactly *B* tokens are used:

$$C_B(q,s)=\mathrm{fill}_B\big(R(q,\{\text{chunks of } s\})\big),\qquad |C_B(q,s)|=B .\qquad(1)$$

The last chunk is trimmed when it does not fit. A reader *G* then gives the answer $\hat a=G(q,C_B(q,s))$, and $Q(s)$ is the mean score over questions. Figure 1 shows the whole design.


::: {custom-style="FigP"}
![](C:\Users\GeniusVipin\Desktop\MyNewPaperData\1My Research Data\RAG Papers\RAG Paper 2\chunking-matters\results\figures\fig1_workflow.png){width=16cm}
:::

::: {custom-style="FigCap"}
**Figure 1.** Study design. Every content-aware strategy is run next to a placebo that has the same chunk lengths in random order. All conditions pass exactly B tokens to the reader.
:::


## 4.2 Chunking strategies

All strategies work on the same token stream, use the same upper limit *T* and never cut inside a word.

- **Fixed.** A new chunk every *T* tokens.
- **Fixed with overlap.** The same, but neighbouring chunks share 20% of their tokens.
- **Sentence packing.** Whole sentences are added to a chunk until the next one would pass *T*.
- **Recursive.** The text is split at paragraph breaks. Paragraphs longer than *T* are split into sentences, and neighbouring small pieces are merged again up to *T*.
- **Paragraph.** One paragraph is one chunk. Pieces under 16 tokens, mostly headings, join the next paragraph, and long paragraphs are split at sentence ends. Small paragraphs are not merged.
- **Semantic.** Sentences are embedded. At each sentence gap the mean vector of the two sentences before is compared with the mean of the two after, and a cut is placed where the cosine distance is above the 80th percentile of the document. Segments longer than *T* are split by sentence packing.
- **Parent–child.** Small child chunks of up to 64 tokens are indexed, but the reader gets the sentence-packed parent of up to *T* tokens.

The first six change where the text is cut. Parent–child changes what is indexed, and is included because it is common in practice.

## 4.3 Length-matched placebo

Let $\boldsymbol\ell=(\ell_1,\dots,\ell_n)$ be the lengths which strategy *s* gives for document *d*. The placebo $\pi s$ draws a random permutation $\pi$ and cuts *d* again with lengths $\ell_{\pi(1)},\dots,\ell_{\pi(n)}$. The number of chunks, the mean length and the whole length distribution stay the same up to a shift of a few tokens, since cuts are moved back to the nearest word start. Only the link between cuts and content is broken. The gain of a strategy over fixed-size chunking *F* then splits into two parts:

$$\underbrace{Q(s)-Q(F)}_{\text{total}}=\underbrace{\mathbb{E}_\pi[Q(\pi s)]-Q(F)}_{\text{length effect}}+\underbrace{Q(s)-\mathbb{E}_\pi[Q(\pi s)]}_{\text{placement effect}} .\qquad(2)$$

The expectation is estimated with five random seeds. The placement effect covers everything that good cut positions bring: evidence that stays whole, and chunk vectors that describe one topic instead of two halves. The length effect covers everything that comes from having shorter or more varied chunks. Algorithm 1 gives the procedure. Building the placebo costs $O(N_d)$ per document and needs no model. Its real cost is one more index per seed.

::: {custom-style="Algo"}
**Algorithm 1.** Length-matched placebo for one strategy

Input: documents D, strategy s, seeds K, limit T, budget B, retriever R, reader G

1:  for each seed k in K do

2:      for each document d in D do

3:          (ℓ₁, …, ℓₙ) ← chunk lengths of s(d, T)

4:          π ← random permutation of 1…n drawn with seed k

5:          cut d after ℓπ(1), ℓπ(1)+ℓπ(2), … tokens; move each cut back to a word start

6:      build the index from the new chunks

7:      for each question q: context ← fill(R(q), B); score_k(q) ← F1(G(q, context))

8:  placement effect ← mean over q of [score of s − mean over k of score_k]

9:  length effect ← mean over q of [mean over k of score_k − score of fixed-size chunking]

:::

## 4.4 How often is evidence cut?

Take an evidence span of *e* tokens. It has *e*-1 inner gaps, and it is damaged if a cut falls in any of them. If the cuts do not depend on content, each gap is a cut with probability close to $1/\bar\ell$, where $\bar\ell$ is the mean chunk length. By linearity the expected number of cuts inside the span is $(e-1)/\bar\ell$, and the union bound gives

$$P(\text{cut})\le\min\Big(1,\frac{e-1}{\bar\ell}\Big).\qquad(3)$$

The two sides are equal when no two cuts can fall inside the same span, which holds when the span is shorter than the shortest chunk. The shape of the length distribution does not appear in the formula, only its mean. This gives a reference for any chunker. If $\hat p_{obs}$ is the observed share of evidence that was cut and $\hat p_{exp}$ the average of (3) over the questions, we define the protection rate

$$\Pi(s)=1-\hat p_{obs}/\hat p_{exp}.\qquad(4)$$

$\Pi=0$ means the chunker is no better than random cuts, and $\Pi=1$ means it never cuts evidence.

## 4.5 Where the answer is lost

Each question ends in exactly one of four states. It is *answered* when the token F1 is at least 0.5. If not, it is *severed* when no chunk in the index holds the full gold span, *not retrieved* when such a chunk exists but none reached the context, and a *reader failure* when a complete span was in the context and the answer was still wrong. For COVID-QA and SQuAD-Long this can be checked exactly, because gold answers are given as character positions.

# 5 Experimental Setup

## 5.1 Data

We needed long documents with gold answers marked by character position, because only then can we see if a cut went through the evidence. Three public sets fit this (Table 2).

- **SQuAD-Long.** The development set of SQuAD v1.1 [31] has 48 Wikipedia articles. We joined the paragraphs of each article back into one long document and kept the paragraph breaks.
- **COVID-QA** [32]. 147 full scientific articles, with questions and answers written by biomedical experts. Answers are longer than in SQuAD.
- **CUAD** [33]. Commercial contracts with clauses marked by lawyers. We sampled 30 contracts from the test part. Its questions are fixed templates ("Governing Law", "Expiration Date") and make sense only inside one contract, so the search is limited to that contract. Clauses are long and are not short answers, so on CUAD we score retrieval only.

Questions were sampled once, going round the documents in turn so that no article dominates. The search for SQuAD-Long and COVID-QA runs over the whole collection.


::: {custom-style="TabCap"}
**Table 2.** Data used in the experiments. Token counts are BERT word pieces.
:::

| Data set | Type | Docs | Tokens | Median doc length | Questions | Median answer length | Search scope | Scored |
|---|---|---|---|---|---|---|---|---|
| SQuAD-Long | Wikipedia | 48 | 329,916 | 6,592 | 500 | 3 | corpus | F1, coverage |
| COVID-QA | Scientific articles | 147 | 903,863 | 5,601 | 500 | 10.5 | corpus | F1, coverage |
| CUAD (sample) | Contracts | 30 | 340,387 | 6,452 | 411 | 47 | document | coverage |



## 5.2 Models

*Retrievers.* The main retriever is BGE-small-en-v1.5 [34], a 384-dimension bi-encoder, with exact cosine search. We also ran BM25 [35] (*k*~1~ = 1.2, *b* = 0.75) and a hybrid of the two by reciprocal rank fusion with *k* = 60 [36].

*Readers.* The main reader is BERT-base [37] fine-tuned on SQuAD v1.1, in the ONNX model zoo version, which has a published exact match of 80.7 on the SQuAD development set. It reads each piece of context in windows of 256 tokens with a stride of 64, and the span with the highest score over all windows is the answer. Scores from separate windows are not perfectly comparable [38], and this is the same for all strategies. We chose an extractive reader on purpose: it cannot answer from memory, so a change in its score comes from the context. As a second reader we used Qwen3-0.6B [39] in 4-bit form, a small generative model, with greedy decoding and without its thinking mode, on the first 100 questions of each QA set.

With a 256-token window centred on the gold answer, the BERT reader reaches F1 0.837 (exact match 0.748) on SQuAD-Long and F1 0.645 on COVID-QA. These are the ceilings for the tables below.

## 5.3 Settings

The upper limit is *T* = 256 tokens and the main budget is *B* = 512 tokens. We also tested *T* ∈ {64, 128, 510}, overlap of 10 and 40%, semantic thresholds at the 90th and 95th percentile, and budgets of 256, 1024 and 2048 tokens. Tokens are BERT word pieces everywhere. The placebo was run for the four content-aware strategies with seeds 0 to 4. All other parts are deterministic. This makes 40 configurations. The main settings, and the margin for the equality test below, were fixed in the configuration file before we looked at any result of the main run.

The experiments ran on an Ubuntu 20.04 server with a 16-core x86-64 processor (8 threads used), 31 GB of memory and no GPU, with Python 3.12 and OpenVINO for the neural models.

## 5.4 Measures and statistics

*Evidence coverage* is the share of the characters of the gold span found in the context. *F1* and *exact match* are the usual token-level answer scores [31]. Because every strategy gets the same number of tokens, higher coverage cannot come from passing more text.

All comparisons are paired by question. Questions from one document are not independent, so we resample documents, not questions: 95% confidence intervals come from 10,000 cluster bootstrap samples, and *p* values from 10,000 sign flips at document level. The *p* values are corrected with the Holm method inside each family of comparisons. We give the paired effect size *d*~z~. Two conditions are called equal only if the 90% interval of their difference lies fully inside ±2 points, which is the two one-sided tests procedure at the 5% level. General advice on testing in NLP is given by Dror et al. [40].

# 6 Results and Analysis

## 6.1 RQ1: How much does the strategy matter?

It matters a lot when the retriever is dense and chunks go up to 256 tokens (Table 3, Figure 2). Fixed-size chunking was the weakest on both QA sets. Paragraph chunking raised F1 by 17.4 points (95% CI 13.4 to 21.5) on SQuAD-Long and by 8.4 points (95% CI 4.7 to 12.1) on COVID-QA. Parent–child was best on COVID-QA, with a gain of 13.5 points (95% CI 9.3 to 17.9). Over both sets all six strategies were better than fixed-size chunking after correction (all *p*~Holm~ < 0.001).

On contracts the picture is weaker. Coverage rose by 8.6 points (95% CI 2.9 to 15.0) with paragraphs (*p*~Holm~ = 0.047) and by 7.4 points (95% CI 2.0 to 12.9) with semantic chunks, though the latter was borderline (*p*~Holm~ = 0.058). The other four differences did not pass the correction. With only 30 contracts the intervals are wide.

Semantic chunking did not repay its extra cost. It had to embed every sentence once more before the index could be built, which doubles the tokens that go through the encoder. Its pooled F1 was 2.8 points lower (95% CI 0.1 to 5.3) than plain paragraph splitting. This comparison was not planned in advance and it does not pass the correction (*p*~Holm~ = 0.178), so we only say that semantic chunking was not better.


::: {custom-style="TabCap"}
**Table 3.** Main results at T = 256, B = 512 with dense retrieval. Best value per column in bold.
:::

| Strategy | Mean chunk length | Tokens encoded (M) | SQuAD F1 | SQuAD EM | COVID F1 | COVID EM | SQuAD cov. | COVID cov. | CUAD cov. |
|---|---|---|---|---|---|---|---|---|---|
| Fixed | 251 | 1.57 | 0.526 | 0.454 | 0.291 | 0.160 | 0.636 | 0.433 | 0.405 |
| Fixed + 20% overlap | 253 | 1.96 | 0.604 | 0.526 | 0.324 | 0.186 | 0.697 | 0.477 | 0.403 |
| Sentence packing | 226 | 1.57 | 0.614 | 0.548 | 0.348 | 0.208 | 0.752 | 0.481 | 0.433 |
| Recursive | 204 | 1.57 | 0.679 | 0.602 | 0.358 | 0.214 | 0.812 | 0.531 | 0.438 |
| Paragraph | 131 | 1.57 | **0.700** | **0.618** | 0.375 | 0.222 | **0.842** | 0.576 | **0.491** |
| Semantic | 123 | 3.15 | 0.657 | 0.570 | 0.363 | 0.210 | 0.824 | 0.547 | 0.479 |
| Parent–child | 47 | 1.57 | 0.687 | 0.614 | **0.426** | **0.268** | 0.840 | **0.610** | 0.462 |

::: {custom-style="TabNote"}
Mean chunk length is for the indexed units, so parent–child shows its child chunks. Tokens encoded counts the sentence pass that semantic chunking needs in addition to the index.
:::



::: {custom-style="FigP"}
![](C:\Users\GeniusVipin\Desktop\MyNewPaperData\1My Research Data\RAG Papers\RAG Paper 2\chunking-matters\results\figures\fig2_core_results.png){width=16cm}
:::

::: {custom-style="FigCap"}
**Figure 2.** Main comparison at T = 256, B = 512 and dense retrieval. (a) Answer F1. (b) Evidence coverage. Bars are 95% cluster bootstrap intervals and dotted lines mark fixed-size chunking.
:::


## 6.2 RQ2: Where the cuts are, or how long the chunks are?

This is the main result of the paper. Table 4 and Figure 3 split each gain by Equation 2. **About half of the gain is only length.** For paragraph chunking the total of 12.9 F1 points divides into 5.7 points from length and 7.2 from placement. For recursive chunking the parts are 5.7 and 5.3, and for semantic chunking 5.6 and 4.5. So a comparison without the placebo would have credited semantic segmentation with 10.1 points, when a chunker that cuts at random, with the same lengths, already gets 5.6 of them.

Placement is still real. All four placement effects on pooled F1 were above zero after correction. On COVID-QA alone all four also passed the correction (*p*~Holm~ from 0.005 to 0.042). On CUAD no placement effect passed it.

The length effect depends on the retriever. With BM25 it disappears: for sentence, recursive and paragraph lengths the placebo is equal to fixed-size chunking within ±2 points of coverage. The placement effect stays, between 1.7 and 6.0 points. This fits the view that a single dense vector loses detail as the text gets longer [12], while BM25 corrects for length in its formula. Length matters because of the embedding, and cut position matters for both.


::: {custom-style="TabCap"}
**Table 4.** Gain over fixed-size chunking split into length and placement effects, in points, with 95% confidence intervals.
:::

| Measure | Strategy | Total | Length effect | Placement effect | d_z, placement |
|---|---|---|---|---|---|
| F1, dense | Sentence packing | 7.2 [4.4, 10.0]* | 3.3 [1.4, 5.2]* | 3.9 [1.8, 6.0]* | 0.12 |
| F1, dense | Recursive | 11.0 [8.2, 13.9]* | 5.7 [3.8, 7.7]* | 5.3 [3.3, 7.3]* | 0.16 |
| F1, dense | Paragraph | 12.9 [10.0, 15.8]* | 5.7 [3.5, 7.8]* | 7.2 [5.0, 9.4]* | 0.22 |
| F1, dense | Semantic | 10.1 [7.3, 12.9]* | 5.6 [3.6, 7.6]* | 4.5 [2.1, 6.8]* | 0.13 |
| Coverage, dense | Sentence packing | 6.6 [4.0, 9.3]* | 2.0 [−0.0, 4.0]* | 4.6 [2.7, 6.6]* | 0.14 |
| Coverage, dense | Recursive | 10.7 [7.9, 13.5]* | 4.3 [2.3, 6.3]* | 6.4 [4.3, 8.6]* | 0.19 |
| Coverage, dense | Paragraph | 14.8 [12.0, 17.9]* | 6.6 [4.4, 8.8]* | 8.3 [6.1, 10.5]* | 0.24 |
| Coverage, dense | Semantic | 12.8 [10.1, 15.6]* | 6.1 [4.1, 8.2]* | 6.7 [4.7, 8.7]* | 0.18 |
| Coverage, BM25 | Sentence packing | 1.8 [0.1, 3.5] | 0.0 [−1.4, 1.6]= | 1.7 [0.5, 3.0]* | 0.07 |
| Coverage, BM25 | Recursive | 2.7 [1.0, 4.5]* | 0.4 [−1.0, 1.9]= | 2.3 [0.9, 3.7]* | 0.09 |
| Coverage, BM25 | Paragraph | 5.5 [3.5, 7.5]* | −0.5 [−2.1, 1.1]= | 6.0 [4.6, 7.4]* | 0.22 |
| Coverage, BM25 | Semantic | 3.8 [2.0, 5.6]* | −1.4 [−3.0, 0.2] | 5.2 [3.7, 6.7]* | 0.18 |

::: {custom-style="TabNote"}
\* Holm-corrected p < 0.05. = equal to zero within ±2 points by the equivalence test. F1 is pooled over 1,000 questions from 195 documents, coverage over 1,411 questions from 225 documents.
:::



::: {custom-style="FigP"}
![](C:\Users\GeniusVipin\Desktop\MyNewPaperData\1My Research Data\RAG Papers\RAG Paper 2\chunking-matters\results\figures\fig3_length_vs_placement.png){width=16cm}
:::

::: {custom-style="FigCap"}
**Figure 3.** Splitting the gain over fixed-size chunking. Black is the total, blue the length effect, orange the placement effect. The grey band is the ±2 point margin of the equality test. Dense retrieval, B = 512.
:::


## 6.3 Does the law for cut damage hold?

Figure 4 sets the observed share of cut evidence against Equation 3. For the placebos on COVID-QA the match is close. With recursive lengths the law expects 7.8% of answers to be cut and we saw 7.8%. Fixed-size chunking behaves like random cutting too (6.5% expected, 6.2% seen). On SQuAD-Long the law works well for the evidence sentence, but the counts for the short answers themselves are too small to judge.

On CUAD the law gives too high values: 37.7% against 26.2% for paragraph lengths. This is the direction we expect from an upper bound. Clauses are long, so several cuts can fall in the same clause, and many clauses are marked in more than one place, where one whole copy is enough.

Content-aware chunkers avoid most of the damage. On COVID-QA the protection rate for the answer span was 0.72 for sentence packing, 0.87 for paragraphs and 0.92 for recursive chunking.


::: {custom-style="FigP"}
![](C:\Users\GeniusVipin\Desktop\MyNewPaperData\1My Research Data\RAG Papers\RAG Paper 2\chunking-matters\results\figures\fig4_boundary_law.png){width=16cm}
:::

::: {custom-style="FigCap"}
**Figure 4.** Share of evidence cut, observed against the value expected under random cuts (Equation 3). Each point is one configuration on one data set. (a) Gold answer span. (b) The full sentence or sentences around it.
:::


## 6.4 RQ3: At which stage is the answer lost?

Cut evidence is easy to imagine, and it is the usual reason given for careful chunking. It is not the main loss (Figure 5). With fixed-size chunks on COVID-QA, 6.2% of the questions failed after a cut through the answer, and 49.2% failed because an intact chunk was there but never reached the context. On SQuAD-Long the values were 0.4% and 35.2%.

So placement helps mostly in an indirect way. On SQuAD-Long, paragraphs and their placebo have the same chunk lengths, but the share of not retrieved questions is 13.8% against 25.2%. The most likely reason is that a chunk about one topic gets a clearer vector than a chunk with two halves. On COVID-QA it is different: the two are almost level in retrieval (39.0% and 40.2%), and paragraphs gain by keeping longer answers whole (1.6% severed against 10.5%). Part of this second gain is then lost again in the reader.


::: {custom-style="FigP"}
![](C:\Users\GeniusVipin\Desktop\MyNewPaperData\1My Research Data\RAG Papers\RAG Paper 2\chunking-matters\results\figures\fig5_loss_stages.png){width=16cm}
:::

::: {custom-style="FigCap"}
**Figure 5.** Where questions end at T = 256, B = 512 and dense retrieval. Shares below 7% are not labelled.
:::


# 7 Comparative Evaluation

## 7.1 Retriever

The spread between strategies depends strongly on the retriever. With dense search the pooled F1 of paragraph chunking was 12.9 points above fixed-size chunking. With BM25 the same gap was 4.5 points. In our setting BM25 was also the better retriever for most strategies. BM25 with plain fixed-size chunks reached a pooled F1 of 0.539, which is level with dense retrieval on paragraph chunks (0.538). Someone who only tests dense retrieval would call chunking a large factor, and someone who only tests BM25 would call it a small one. Both would be right for their system.

Parent–child is the exception. It gains 15.1 coverage points under dense search and 0.9 under BM25, where its small index units give almost nothing.

## 7.2 Generative reader

The generative reader gave a weaker and less certain picture (Table 5). All four content-aware strategies had a higher mean F1 than fixed-size chunking, but the gains were small, from 2.8 to 7.5 points, and none passed the correction. Paragraph chunking was above its placebo by 4.9 points (95% CI −0.4 to 10.2, *p*~Holm~ = 0.304) and semantic chunking by 4.1 points (95% CI −2.1 to 10.0, *p*~Holm~ = 0.383). The order of the strategies also changed, with paragraph chunking first here.

Two reasons can be named. The sample is small: 200 questions and one placebo seed. But this does not explain everything, since on the same 200 questions the BERT reader shows a gain of 12.0 points (95% CI 5.9 to 18.1) for paragraphs over fixed-size chunking. The other reason is the model. Even with the gold window in the prompt Qwen3-0.6B reached a pooled F1 of only 0.545, because it often answers in its own words or misses the point. A weak reader turns better context into fewer better answers. So the split into length and placement is shown for the extractive reader and for evidence coverage. For generative models it is still open, and we do not claim it.


::: {custom-style="TabCap"}
**Table 5.** Generative reader (Qwen3-0.6B) on 100 questions per data set, B = 512, dense retrieval.
:::

| Context from | SQuAD F1 | SQuAD contains | COVID F1 | COVID contains | Both F1 | Both contains |
|---|---|---|---|---|---|---|
| Fixed | 0.348 | 0.400 | 0.254 | 0.210 | 0.301 | 0.305 |
| Sentence packing | 0.422 | 0.470 | 0.235 | 0.200 | 0.329 | 0.335 |
| Recursive | 0.408 | 0.460 | 0.272 | 0.180 | 0.340 | 0.320 |
| Paragraph | 0.435 | 0.450 | 0.316 | 0.220 | 0.375 | 0.335 |
| Semantic | 0.461 | 0.510 | 0.272 | 0.250 | 0.366 | 0.380 |
| Placebo of paragraph | 0.375 | 0.380 | 0.278 | 0.220 | 0.326 | 0.300 |
| Placebo of semantic | 0.400 | 0.440 | 0.251 | 0.160 | 0.326 | 0.300 |
| Gold window (ceiling) | 0.583 | 0.650 | 0.507 | 0.420 | 0.545 | 0.535 |

::: {custom-style="TabNote"}
Contains is the share of answers that include a gold answer as a phrase. One placebo seed.
:::


## 7.3 Relation to earlier findings

Our numbers can be compared with earlier papers only in direction, since data and models differ. Qu et al. [3] reported that semantic chunking brings no steady gain over fixed-size chunking. We do see a gain over fixed-size, but around half of it is length, and there is none over paragraphs. Chauhan and Hegde [7] found that strategy explains 0.9 to 2.0% of variance in retrieval. In our grid of three strategies, four sizes, four budgets, three retrievers and three data sets, strategy explains 1.1% of the variance of mean coverage, which is close to theirs. Chunk size explains 15.8%, budget 30.0% and data set 40.2%. A small share of variance and a gain of ten points can both be true: the variance share is averaged over retrievers and sizes for which strategy hardly matters.

# 8 Ablation and Sensitivity Analysis

**Chunk size.** This was a stronger lever than the strategy (Table 6, Figure 6). Going from *T* = 256 to *T* = 64 raised pooled F1 of plain fixed-size chunking by 11.9 points (95% CI 8.8 to 15.1). At *T* = 64 the advantage of recursive over fixed-size chunking was 0.6 points (95% CI −1.9 to 3.0) on F1, although coverage was still higher by 5.0 points (95% CI 2.8 to 7.3). A likely reason is that with small chunks several neighbouring pieces are often fetched together, so a bad cut costs less. The best pooled F1 in this sweep was at *T* = 128 with recursive or sentence chunks. Long chunks were bad for every strategy.

**Overlap.** An overlap of 10% already gave most of the gain (F1 0.578 against 0.526 on SQuAD-Long and 0.320 against 0.291 on COVID-QA). More overlap did not help further in a clear way, and an overlap of 40% makes the index about 1.6 times larger. Bennani and Moslonka [26] found no benefit from overlap. They used a sparse neural retriever and we used a dense one, which could explain the difference.

**Semantic threshold.** The 80th percentile was better than the 90th and 95th (F1 on SQuAD-Long 0.657, 0.622 and 0.605). A higher threshold gives fewer and longer chunks. What looks like tuning of a semantic setting is, at least partly, tuning of length.

**Budget.** The gap closes as more text is passed. Between paragraph and fixed-size chunks the difference in pooled F1 was 15.9 points at *B* = 256 and 7.0 at *B* = 1024.


::: {custom-style="TabCap"}
**Table 6.** Effect of the chunk limit T at B = 512 with dense retrieval. Fix = fixed, Sen = sentence packing, Rec = recursive.
:::

| T | SQuAD F1 Fix | SQuAD F1 Sen | SQuAD F1 Rec | COVID F1 Fix | COVID F1 Sen | COVID F1 Rec | CUAD cov. Fix | CUAD cov. Sen | CUAD cov. Rec |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.670 | 0.670 | 0.672 | 0.386 | 0.392 | 0.396 | 0.527 | 0.543 | 0.541 |
| 128 | 0.636 | 0.692 | 0.693 | 0.372 | 0.408 | 0.413 | 0.479 | 0.499 | 0.490 |
| 256 | 0.526 | 0.614 | 0.679 | 0.291 | 0.348 | 0.358 | 0.405 | 0.433 | 0.438 |
| 510 | 0.384 | 0.421 | 0.480 | 0.236 | 0.260 | 0.301 | 0.264 | 0.288 | 0.302 |




::: {custom-style="FigP"}
![](C:\Users\GeniusVipin\Desktop\MyNewPaperData\1My Research Data\RAG Papers\RAG Paper 2\chunking-matters\results\figures\fig6_sweeps.png){width=16cm}
:::

::: {custom-style="FigCap"}
**Figure 6.** Sensitivity to chunk size (a, b) at B = 512 and to context budget (c, d) at T = 256. Values are the mean of SQuAD-Long and COVID-QA with dense retrieval. F1 was not measured at B = 2048.
:::


# 9 Discussion

**What we learn about chunking.** Two things are hidden in the phrase "a better chunker". One is that its chunks are shorter or more varied. The other is that its cuts respect the text. Under dense retrieval both are worth about the same in our data. The first is cheap, because anyone can lower the chunk size of a fixed splitter. The second is also cheap when documents have clear paragraphs.

**What we learn about evaluation.** A study that compares chunkers with different length profiles is partly a study of chunk size. The placebo makes this visible at the price of a few more indexes, and it needs no labels and no training. We would like to see it used as a routine check when a new chunker is proposed: before we say that a method finds meaningful segments, it should beat its own lengths in random order.

**Practical advice.** These points hold for systems similar to ours, with small encoders and factual questions.

- Tune chunk size first. With a dense retriever, start near 64 to 128 tokens and not at 512.
- If the documents have paragraphs, cut at paragraphs. It costs nothing, and in our test semantic chunking was not better.
- If long chunks are needed for other reasons, cut position becomes more important, so avoid plain fixed cuts or at least add 10 to 20% overlap.
- Test BM25 or a hybrid before spending effort on a complex chunker.
- For long evidence such as contract clauses, use Equation 3 to estimate how often plain cuts would break it.

# 10 Limitations and Threats to Validity

**Data.** The questions of SQuAD were written while looking at single paragraphs, so paragraph chunking has a natural advantage there. The gain on SQuAD-Long should be read as an upper value. COVID-QA and CUAD do not have this problem, and there the gains are smaller. All three sets have factual questions with one place of evidence in English text. Multi-hop questions, summaries, tables and scanned files are not covered.

**Models.** The embedder and both readers are small. BERT was trained on SQuAD data, although not on the development part. Stronger embedders with long input may lose less detail on long chunks, and then the length effect should shrink. Larger generators may also use wider context better. With our small generator the gains were not significant, so the main finding rests on the extractive reader and on evidence coverage, which does not depend on a reader.

**Measures.** The extractive reader looks at each piece separately, so it cannot join an answer from two neighbouring chunks. This can make cut evidence look a little worse than it would be for a generator that reads the full prompt. F1 against one reference also punishes correct answers with other wording, mainly on COVID-QA.

**Design.** The placebo keeps the lengths but also breaks sentence starts, so the placement effect contains both topic and plain grammar. The sentence packing result shows how much respecting sentences alone brings (3.9 points). Five seeds were used, and the standard deviation of mean F1 between seeds was at most 1.7 points on a single data set. With 30 contracts, CUAD has low power, and a missing effect there is not evidence of no effect.

**Literature.** Some large databases were not open to us, so a similar control may exist in work we did not see.

# 11 Conclusion

We compared seven chunking strategies for RAG with equal context, and tested four of them against a placebo with the same chunk lengths in random order. Under dense retrieval and with an extractive reader, content-aware chunking raised answer F1 by 7.2 to 12.9 points over fixed-size chunking at a limit of 256 tokens. About half of that came from chunk length alone. The other half came from where the cuts were placed, and it stayed present under BM25, where the length part was gone. Few answers were lost because a cut went through them. Most were lost because the right chunk was never found. Simple paragraph splitting did as well as semantic segmentation or better, and with chunks of 64 tokens even plain fixed-size splitting came close to the structured methods. A small generative reader showed the same direction without significance. Chunking does matter, but part of what is reported as smart segmentation is just shorter chunks.

# 12 Future Work

Four steps follow from here. The first is to repeat the placebo test with larger embedders, long-context generators and late chunking, where the document is encoded before it is cut. The second is to add multi-hop questions, for which evidence sits in more than one chunk. The third is a placebo that keeps sentence borders and shuffles only the grouping of sentences, to separate grammar from topic. The last is to run the same control on LLM-based chunkers. They are expensive, and it is worth knowing how much of their gain is length.

# Declarations

**Data availability.** All data sets are public: SQuAD v1.1 (https://github.com/rajpurkar/SQuAD-explorer), COVID-QA (https://github.com/deepset-ai/COVID-QA) and CUAD (https://github.com/TheAtticusProject/cuad). Question-level results are supplied with the code.

**Code availability.** The complete code, settings and result files are supplied as supplementary material. Public repository: [AUTHOR TO ADD LINK].

**Funding.** [AUTHOR TO CONFIRM]

**Conflict of interest.** [AUTHOR TO CONFIRM]

**Ethics statement.** [AUTHOR TO CONFIRM]. The study used only public text data and involved no human participants or animals.

**Author contributions (CRediT).** [AUTHOR TO FILL]

**Acknowledgements.** [AUTHOR TO FILL]

**Use of AI tools.** Claude (Anthropic; model Claude Opus 5.6) was used to search the literature, design the study, write and run the code, analyse the results, and draft this manuscript. The author must review the design, code, results, references and text, and takes full responsibility for the content. [AUTHOR TO CONFIRM after review]. BGE-small-en-v1.5, BERT-base and Qwen3-0.6B were used as objects of the experiments, not as writing tools.

# References

::: {custom-style="Ref"}
\[1\] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W. Yih, T. Rocktäschel, S. Riedel, D. Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. Advances in Neural Information Processing Systems 33 (2020) 9459–9474. https://arxiv.org/abs/2005.11401
:::

::: {custom-style="Ref"}
\[2\] W. Fan, Y. Ding, L. Ning, S. Wang, H. Li, D. Yin, T.-S. Chua, Q. Li. A survey on RAG meeting LLMs: Towards retrieval-augmented large language models. Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD) (2024) 6491–6501. https://doi.org/10.1145/3637528.3671470 [VERIFY]
:::

::: {custom-style="Ref"}
\[3\] R. Qu, R. Tu, F.S. Bao. Is semantic chunking worth the computational cost? Findings of the Association for Computational Linguistics: NAACL 2025 (2025) 2155–2177. https://doi.org/10.18653/v1/2025.findings-naacl.114
:::

::: {custom-style="Ref"}
\[4\] Z. Wang, C. Gao, C. Xiao, Y. Huang, S. Si, K. Luo, Y. Bai, W. Li, T. Duan, C. Lv, G. Lu, G. Chen, F. Qi, M. Sun. Document segmentation matters for retrieval-augmented generation. Findings of the Association for Computational Linguistics: ACL 2025 (2025) 8063–8075. https://doi.org/10.18653/v1/2025.findings-acl.422
:::

::: {custom-style="Ref"}
\[5\] A.V. Duarte, J.D.S. Marques, M. Graça, M. Freire, L. Li, A.L. Oliveira. LumberChunker: Long-form narrative document segmentation. Findings of the Association for Computational Linguistics: EMNLP 2024 (2024) 6473–6486. https://doi.org/10.18653/v1/2024.findings-emnlp.377
:::

::: {custom-style="Ref"}
\[6\] M.A. Shaukat, M. Adnan, C.C.N. Kuhn. A systematic investigation of document chunking strategies and embedding sensitivity. arXiv preprint arXiv:2603.06976 (2026). https://doi.org/10.48550/arXiv.2603.06976
:::

::: {custom-style="Ref"}
\[7\] A. Chauhan, N. Hegde. Chunking is not the bottleneck: Why RAG evaluation must look beyond segmentation strategy. Proceedings of the 15th International Conference on Data Science, Technology and Applications (DATA), vol. 1 (2026) 605–612. https://doi.org/10.5220/0015150400004091
:::

::: {custom-style="Ref"}
\[8\] V. Karpukhin, B. Oguz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen, W. Yih. Dense passage retrieval for open-domain question answering. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP) (2020) 6769–6781. https://doi.org/10.18653/v1/2020.emnlp-main.550
:::

::: {custom-style="Ref"}
\[9\] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, H. Hajishirzi. When not to trust language models: Investigating effectiveness of parametric and non-parametric memories. Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL) (2023) 9802–9822. https://doi.org/10.18653/v1/2023.acl-long.546
:::

::: {custom-style="Ref"}
\[10\] N.F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, P. Liang. Lost in the middle: How language models use long contexts. Transactions of the Association for Computational Linguistics 12 (2024) 157–173. https://doi.org/10.1162/tacl_a_00638
:::

::: {custom-style="Ref"}
\[11\] Y. Du, M. Tian, S. Ronanki, S. Rongali, S.B. Bodapati, A. Galstyan, A. Wells, R. Schwartz, E.A. Huerta, H. Peng. Context length alone hurts LLM performance despite perfect retrieval. Findings of the Association for Computational Linguistics: EMNLP 2025 (2025) 23281–23298. https://doi.org/10.18653/v1/2025.findings-emnlp.1264
:::

::: {custom-style="Ref"}
\[12\] Y. Luan, J. Eisenstein, K. Toutanova, M. Collins. Sparse, dense, and attentional representations for text retrieval. Transactions of the Association for Computational Linguistics 9 (2021) 329–345. https://doi.org/10.1162/tacl_a_00369
:::

::: {custom-style="Ref"}
\[13\] M.A. Hearst. TextTiling: Segmenting text into multi-paragraph subtopic passages. Computational Linguistics 23 (1997) 33–64. https://aclanthology.org/J97-1003
:::

::: {custom-style="Ref"}
\[14\] C. Kiss, M. Nagy, P. Szilágyi. Max–Min semantic chunking of documents for RAG application. Discover Computing 28 (2025) 117. https://doi.org/10.1007/s10791-025-09638-7
:::

::: {custom-style="Ref"}
\[15\] J. Zhao, Z. Ji, Z. Fan, H. Wang, S. Niu, B. Tang, F. Xiong, Z. Li. MoC: Mixtures of text chunking learners for retrieval-augmented generation system. Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL) (2025) 5172–5189. https://doi.org/10.18653/v1/2025.acl-long.258
:::

::: {custom-style="Ref"}
\[16\] W. Lu, K. Chen, Z. Shen, R. Qiao, X. Sun. HiChunk: Evaluating and enhancing retrieval augmented generation with hierarchical chunking. Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL) (2026) 29738–29753. https://doi.org/10.18653/v1/2026.acl-long.1372
:::

::: {custom-style="Ref"}
\[17\] Y. Zhang, X. Zhao, Z.Z. Wang, C. Yang, J. Wei, T. Wu. cAST: Enhancing code retrieval-augmented generation with structural chunking via abstract syntax tree. Findings of the Association for Computational Linguistics: EMNLP 2025 (2025) 8106–8116. https://doi.org/10.18653/v1/2025.findings-emnlp.430
:::

::: {custom-style="Ref"}
\[18\] T. Chen, H. Wang, S. Chen, W. Yu, K. Ma, X. Zhao, H. Zhang, D. Yu. Dense X retrieval: What retrieval granularity should we use? Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP) (2024) 15159–15177. https://doi.org/10.18653/v1/2024.emnlp-main.845
:::

::: {custom-style="Ref"}
\[19\] Z. Zhong, H. Liu, X. Cui, X. Zhang, Z. Qin. Mix-of-Granularity: Optimize the chunking granularity for retrieval-augmented generation. Proceedings of the 31st International Conference on Computational Linguistics (COLING) (2025) 5756–5774. https://aclanthology.org/2025.coling-main.384
:::

::: {custom-style="Ref"}
\[20\] W. Zhang, Y.-H. Jiang, Y. Cao, Y. Wu. FreeChunker: A cross-granularity chunking framework. Findings of the Association for Computational Linguistics: ACL 2026 (2026) 14853–14865. https://doi.org/10.18653/v1/2026.findings-acl.730
:::

::: {custom-style="Ref"}
\[21\] M. Günther, I. Mohr, D.J. Williams, B. Wang, H. Xiao. Late chunking: Contextual chunk embeddings using long-context embedding models. arXiv preprint arXiv:2409.04701 (2024). https://doi.org/10.48550/arXiv.2409.04701
:::

::: {custom-style="Ref"}
\[22\] K. Luo, Z. Liu, S. Xiao, T. Zhou, Y. Chen, J. Zhao, K. Liu. Landmark embedding: A chunking-free embedding method for retrieval augmented long-context large language models. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL) (2024) 3268–3281. https://doi.org/10.18653/v1/2024.acl-long.180
:::

::: {custom-style="Ref"}
\[23\] C. Merola, J. Singh. Reconstructing context: Evaluating advanced chunking strategies for retrieval-augmented generation. International Workshop on Knowledge-Enhanced Information Retrieval, Springer (2025) 3–18. https://doi.org/10.48550/arXiv.2504.19754
:::

::: {custom-style="Ref"}
\[24\] S.R. Bhat, M. Rudat, J. Spiekermann, N. Flores-Herr. Rethinking chunk size for long-document retrieval: A multi-dataset analysis. arXiv preprint arXiv:2505.21700 (2025). https://doi.org/10.48550/arXiv.2505.21700
:::

::: {custom-style="Ref"}
\[25\] X. Wang, Z. Wang, X. Gao, F. Zhang, Y. Wu, Z. Xu, T. Shi, Z. Wang, S. Li, Q. Qian, R. Yin, C. Lv, X. Zheng, X. Huang. Searching for best practices in retrieval-augmented generation. Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP) (2024) 17716–17736. https://doi.org/10.18653/v1/2024.emnlp-main.981
:::

::: {custom-style="Ref"}
\[26\] S. Bennani, C. Moslonka. A systematic analysis of chunking strategies for reliable question answering. arXiv preprint arXiv:2601.14123 (2026). https://doi.org/10.48550/arXiv.2601.14123
:::

::: {custom-style="Ref"}
\[27\] L. Caspari, K. Ghosh Dastidar, M. Dinzinger, J. Mitrović, M. Granitzer. When is complex chunking worth it? A multi-objective evaluation of chunking methods at scale. Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM) (2026). https://doi.org/10.1145/3799682.3839948
:::

::: {custom-style="Ref"}
\[28\] H. Brådland, M. Goodwin, P.-A. Andersen, A.S. Nossum, A. Gupta. A new HOPE: Domain-agnostic automatic evaluation of text chunking. Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR) (2025). https://doi.org/10.1145/3726302.3729882
:::

::: {custom-style="Ref"}
\[29\] J. Hui, D. Deng, C. Zhou, Z. Zhang, C. Wu. Same evidence, different decisions: Document segmentation bias in retrieval-augmented generation. Findings of the Association for Computational Linguistics: EMNLP 2026 (2026) 50364–50386. https://doi.org/10.18653/2026.findings-emnlp.2343
:::

::: {custom-style="Ref"}
\[30\] D. Banerjee, O. Aijaz, A. Tabassum, Z. Xie, P. Nakov, V. Stoyanov. The bottleneck is retrieval, not reading: Diagnosing evidence-based generation with RAG for long context question answering. Findings of the Association for Computational Linguistics: EMNLP 2026 (2026) 47578–47613. https://doi.org/10.18653/2026.findings-emnlp.2222
:::

::: {custom-style="Ref"}
\[31\] P. Rajpurkar, J. Zhang, K. Lopyrev, P. Liang. SQuAD: 100,000+ questions for machine comprehension of text. Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP) (2016) 2383–2392. https://doi.org/10.18653/v1/D16-1264
:::

::: {custom-style="Ref"}
\[32\] T. Möller, A. Reina, R. Jayakumar, M. Pietsch. COVID-QA: A question answering dataset for COVID-19. Proceedings of the 1st Workshop on NLP for COVID-19 at ACL 2020 (2020). https://aclanthology.org/2020.nlpcovid19-acl.18
:::

::: {custom-style="Ref"}
\[33\] D. Hendrycks, C. Burns, A. Chen, S. Ball. CUAD: An expert-annotated NLP dataset for legal contract review. Advances in Neural Information Processing Systems, Datasets and Benchmarks Track (2021). https://arxiv.org/abs/2103.06268 [VERIFY]
:::

::: {custom-style="Ref"}
\[34\] S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, J.-Y. Nie. C-Pack: Packed resources for general Chinese embeddings. Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR) (2024) 641–649. https://doi.org/10.1145/3626772.3657878 [VERIFY]
:::

::: {custom-style="Ref"}
\[35\] S. Robertson, H. Zaragoza. The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval 3 (2009) 333–389. https://doi.org/10.1561/1500000019 [VERIFY]
:::

::: {custom-style="Ref"}
\[36\] G.V. Cormack, C.L.A. Clarke, S. Büttcher. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR) (2009) 758–759. https://doi.org/10.1145/1571941.1572114
:::

::: {custom-style="Ref"}
\[37\] J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. BERT: Pre-training of deep bidirectional transformers for language understanding. Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL-HLT) (2019) 4171–4186. https://doi.org/10.18653/v1/N19-1423
:::

::: {custom-style="Ref"}
\[38\] C. Clark, M. Gardner. Simple and effective multi-paragraph reading comprehension. Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL) (2018) 845–855. https://doi.org/10.18653/v1/P18-1078
:::

::: {custom-style="Ref"}
\[39\] A. Yang, A. Li, B. Yang, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388 (2025). https://doi.org/10.48550/arXiv.2505.09388
:::

::: {custom-style="Ref"}
\[40\] R. Dror, G. Baumer, S. Shlomov, R. Reichart. The hitchhiker's guide to testing statistical significance in natural language processing. Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL) (2018) 1383–1392. https://doi.org/10.18653/v1/P18-1128
:::