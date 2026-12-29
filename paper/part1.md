# Introduction

A language model can only answer from the text it is given. In retrieval-augmented generation (RAG) that text comes from a search over a document collection, and the found passages are placed in the prompt before the model writes its answer [@lewis; @fan]. Before any search can happen, someone has to decide what a passage is. Long documents are cut into chunks, each chunk gets a vector, and from then on the chunk is the only thing the system can find. If the cut falls in a bad place, no later step can repair it fully.

Most RAG toolkits offer a list of chunkers: fixed length, sentence based, recursive, paragraph based, semantic. Choosing between them is still largely guesswork, and published advice does not agree. Qu et al. [@qu] found that semantic chunking does not bring steady gains which would justify its cost. Wang et al. [@pic] and Duarte et al. [@lumber] report clear gains from content-aware segments. Shaukat et al. [@shaukat] tested 36 methods and saw large gaps between them, while Chauhan and Hegde [@chauhan] found that chunking strategy explained only 0.9 to 2.0% of the variance in their retrieval scores.

We think part of this conflict comes from how the comparisons are set up. When one chunker is swapped for another, two things change at once. The cuts move to new places, and the lengths of the chunks change too. A paragraph chunker does not only cut at paragraph ends, it also makes many short chunks. Short chunks are easier for a dense retriever to match, and more of them fit into the prompt. So when paragraph chunking wins, we cannot say if it won because paragraphs are meaningful units or just because the chunks were smaller. The same doubt holds for semantic chunking. A second problem is the prompt itself. Many studies pass the top five chunks to the model whatever their size, so a strategy with longer chunks simply gives the reader more text.

This paper separates these effects. For every content-aware chunker we build a placebo: we take the chunk lengths it produced for a document, shuffle their order, and cut the same document again with the shuffled lengths. The placebo has the same number of chunks and the same length distribution, but its cuts know nothing about the content. If a chunker beats its own placebo, the position of its cuts is doing real work. If it only beats fixed-size chunking and not the placebo, the gain was about length. We also give every strategy exactly the same number of context tokens.

We ask four questions.

- **RQ1.** How much does the chunking strategy change answer quality when the context budget is equal?
- **RQ2.** How much of that change comes from where the cuts are, and how much from how long the chunks are?
- **RQ3.** At which stage is the answer lost: at the cut, in the search, or in the reading?
- **RQ4.** How far do the findings depend on the retriever, the chunk size, the context budget and the reader?

# Related Work

## Literature search

We searched for work from 2021 to 2026 on document segmentation for retrieval and RAG. The search string was: *("retrieval-augmented generation" OR RAG OR "dense retrieval") AND (chunking OR "document segmentation" OR "text segmentation" OR "retrieval granularity")*. Two routes were used. First, the string was applied to titles and abstracts in the open metadata files of the ACL Anthology (ACL, EMNLP, NAACL, EACL, COLING, TACL and Findings volumes, 2021 to 2026, as far as we could download them). This covered 30,639 records and returned 43 matches, which we screened by title and, for the closest ones, by abstract. Second, a general web search was used to find arXiv preprints, ACM and SciTePress proceedings, and journal articles. We kept studies that compare or propose segmentation methods for text retrieval or question answering. We left out work on images, speech and robot action chunking, and papers where chunking is only mentioned in passing. Scopus, Web of Science, IEEE Xplore, ScienceDirect and Google Scholar were not open to us as searchable databases, so this is a structured review and not a full PRISMA review, and we do not give a PRISMA flow count for the second route.

## Retrieval-augmented generation and its passages

Lewis et al. [@lewis] joined a dense retriever with a sequence-to-sequence generator and indexed Wikipedia in passages of fixed size. Dense passage retrieval [@dpr] had used 100-word blocks, and this habit stayed. Fan et al. [@fan] review how the field grew after that. External text helps most where the model's own memory is weak, for example for less popular facts [@mallen]. But more text is not always better. Models use evidence in the middle of a long prompt less well than evidence at the ends [@lost], and long input alone can hurt even when all the needed evidence is present [@du]. These two results are the reason why we hold the context budget constant. Luan et al. [@luan] showed another limit that matters here: a vector of fixed size keeps less and less detail as the text behind it gets longer. Chunk length is therefore not a neutral setting for a dense retriever.

## Methods for chunking

The idea of dividing text by topic is older than RAG. TextTiling [@hearst] placed cuts where the vocabulary of neighbouring blocks changed. Semantic chunkers follow the same idea with sentence embeddings, and Max–Min chunking [@kiss] is a recent example. Language models can also choose the cuts. LumberChunker [@lumber] asks a model where the content starts to shift, MoC [@moc] trains small models to write the splitting rules, and PIC [@pic] groups sentences by their closeness to a document summary. HiChunk [@hichunk] keeps several levels of structure and merges them at search time. For source code, cAST [@cast] cuts along the syntax tree.

Other work changes the unit rather than the cut. Dense X Retrieval [@densex] indexes single propositions. Late chunking [@late] embeds the full document first and cuts afterwards, so each chunk vector carries some of the surrounding text. Landmark embedding [@landmark] avoids chunks altogether.

## Studies that compare chunkers

Table 1 lists the comparisons closest to ours. Qu et al. [@qu] tested semantic against fixed-size chunking on three tasks. Merola and Singh [@merola] compared late chunking and contextual retrieval. Bhat et al. [@bhat] looked only at chunk size over several datasets. Wang et al. [@best] included chunking in a wider search for good RAG settings. Bennani and Moslonka [@bennani] varied method, size, overlap and context length on Natural Questions and found no benefit from overlap. Shaukat et al. [@shaukat] is the widest study in number of methods, but it stops at retrieval and gives no generated answers. Caspari et al. [@caspari] add system cost and corpus size. Chauhan and Hegde [@chauhan] are nearest to our question. They noticed that structure-aware chunkers often add the heading to the chunk as well, and they separated this heading effect from the effect of the cut. They did not separate length.

A few studies do pay attention to length. Zhao et al. [@moc] tuned every method to the same average chunk length. Kuehlkamp et al. [@kuehl] did the same for each document, and compared section borders with fixed windows of equal mean size. Their paper also uses a placebo, but for another purpose: it puts heading paths from other documents in front of the chunks, to test if the heading text itself carries information. They measured retrieval only. Zhong et al. [@entropy] compared semantic chunks with fully random cuts, in a study of the entropy of language and not of retrieval, and the random chunks did not keep the lengths of the semantic ones.

HOPE [@hope] scores chunks without running a full RAG system. Hui et al. [@hui] show that re-cutting the same evidence can flip a model's choice, so segmentation matters even after search is finished. Banerjee et al. [@banerjee] argue that retrieval and not reading is the weak point of RAG on long text, which agrees with part of what we find.

TABLE:lit

# Research Gap and Contributions

From this reading we see four gaps.

1. **Cut position and chunk length are mixed together.** Two studies in Table 1 match the average length, but chunks with the same average can still have very different lengths. We found no comparison which keeps the full set of chunk lengths of a method and makes only the cut positions random.
2. **Context is often not equal.** Passing a fixed number of chunks gives more text to strategies with longer chunks. Filling the prompt up to a token budget solves this [@bennani], but only some studies do it.
3. **Losses are not traced to a stage.** A wrong answer may come from a cut through the evidence, from a missed search, or from the reader. A single final score hides this.
4. **Small differences are reported without a test of equality.** Failing to find a significant difference is not proof that two chunkers are equal.

We take the first gap as the main one, since it affects how every other result is read. Gaps 2 to 4 are handled by the design around it. Our contributions are:

- **A length-matched placebo control for chunking studies.** It splits the gain of any chunker over fixed-size chunking into a length effect and a placement effect that add up exactly. It needs no model and works with any chunker.
- **A simple law for cut damage.** For cuts that ignore content, the chance that a piece of evidence is cut depends only on its length and on the mean chunk length. We test this law on data and use it to say how much damage a chunker avoids.
- **An end-to-end study with equal context.** Seven strategies, 40 configurations, three document types, three retrievers and two readers, with document-level resampling, Holm correction and equivalence tests.
- **Open code** that runs on an ordinary computer without a dedicated GPU, with question-level output for re-analysis.

What is new here is the control and what it shows, not another chunker. Random cuts and equal average length have both been used before. As far as we know, nobody has yet kept the exact lengths of each chunker, randomised only the positions, and followed the effect through to the answers in RAG.

# Methodology

## Problem setting

A document $d$ is a sequence of $N_d$ tokens. A chunking strategy $s$ returns cut positions $0=c_0<c_1<\dots<c_{n}=N_d$, which give chunks with lengths $\ell_i=c_i-c_{i-1}$ and $\ell_i\le T$. Let $R$ be a retriever that orders all chunks for a question $q$, and let $B$ be the context budget in tokens. The context is built from the ranked chunks in order until exactly $B$ tokens are used:

$$C_B(q,s)=\mathrm{fill}_B\big(R(q,\{\text{chunks of } s\})\big),\qquad |C_B(q,s)|=B .$$ {#eq1}

The last chunk is trimmed when it does not fit. A reader $G$ then gives the answer $\hat a=G(q,C_B(q,s))$, and $Q(s)$ is the mean score over questions. Figure 1 shows the whole design.

FIGURE:fig1_workflow|Study design. Every content-aware strategy is run next to a placebo that has the same chunk lengths in random order. All conditions pass exactly B tokens to the reader.

## Chunking strategies

All strategies work on the same token stream, use the same upper limit $T$ and never cut inside a word.

- **Fixed.** A new chunk every $T$ tokens.
- **Fixed with overlap.** The same, but neighbouring chunks share 20% of their tokens.
- **Sentence packing.** Whole sentences are added to a chunk until the next one would pass $T$.
- **Recursive.** The text is split at paragraph breaks. Paragraphs longer than $T$ are split into sentences, and neighbouring small pieces are merged again up to $T$.
- **Paragraph.** One paragraph is one chunk. Pieces under 16 tokens, mostly headings, join the next paragraph, and long paragraphs are split at sentence ends. Small paragraphs are not merged.
- **Semantic.** Sentences are embedded. At each sentence gap the mean vector of the two sentences before is compared with the mean of the two after, and a cut is placed where the cosine distance is above the 80th percentile of the document. Segments longer than $T$ are split by sentence packing.
- **Parent–child.** Small child chunks of up to 64 tokens are indexed, but the reader gets the sentence-packed parent of up to $T$ tokens.

The first six change where the text is cut. Parent–child changes what is indexed, and is included because it is common in practice.

## Length-matched placebo

Let $\boldsymbol\ell=(\ell_1,\dots,\ell_n)$ be the lengths which strategy $s$ gives for document $d$. The placebo $\pi s$ draws a random permutation $\pi$ and cuts $d$ again with lengths $\ell_{\pi(1)},\dots,\ell_{\pi(n)}$. The number of chunks, the mean length and the whole length distribution stay the same up to a shift of a few tokens, since cuts are moved back to the nearest word start. Only the link between cuts and content is broken. The gain of a strategy over fixed-size chunking $F$ then splits into two parts:

$$\underbrace{Q(s)-Q(F)}_{\text{total}}=\underbrace{\mathbb{E}_\pi[Q(\pi s)]-Q(F)}_{\text{length effect}}+\underbrace{Q(s)-\mathbb{E}_\pi[Q(\pi s)]}_{\text{placement effect}} .$$ {#eq2}

The expectation is estimated with five random seeds. The placement effect covers everything that good cut positions bring: evidence that stays whole, and chunk vectors that describe one topic instead of two halves. The length effect covers everything that comes from having shorter or more varied chunks. Algorithm 1 gives the procedure. Building the placebo costs $O(N_d)$ per document and needs no model. Its real cost is one more index per seed.

ALGORITHM

## How often is evidence cut?

Take an evidence span of $e$ tokens. It has $e-1$ inner gaps, and it is damaged if a cut falls in any of them. If the cuts do not depend on content, each gap is a cut with probability close to $1/\bar\ell$, where $\bar\ell$ is the mean chunk length. By linearity the expected number of cuts inside the span is $(e-1)/\bar\ell$, and the union bound gives

$$P(\text{cut})\le\min\Big(1,\frac{e-1}{\bar\ell}\Big).$$ {#eq3}

The two sides are equal when no two cuts can fall inside the same span, which holds when the span is shorter than the shortest chunk. The shape of the length distribution does not appear in the formula, only its mean. This gives a reference for any chunker. If $\hat p_{obs}$ is the observed share of evidence that was cut and $\hat p_{exp}$ the average of (3) over the questions, we define the protection rate

$$\Pi(s)=1-\hat p_{obs}/\hat p_{exp}.$$ {#eq4}

$\Pi=0$ means the chunker is no better than random cuts, and $\Pi=1$ means it never cuts evidence.

## Where the answer is lost

Each question ends in exactly one of four states. It is *answered* when the token F1 is at least 0.5. If not, it is *severed* when no chunk in the index holds the full gold span, *not retrieved* when such a chunk exists but none reached the context, and a *reader failure* when a complete span was in the context and the answer was still wrong. For COVID-QA and SQuAD-Long this can be checked exactly, because gold answers are given as character positions.
