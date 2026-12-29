# Experimental Setup

## Data

We needed long documents with gold answers marked by character position, because only then can we see if a cut went through the evidence. Three public sets fit this (Table 2).

- **SQuAD-Long.** The development set of SQuAD v1.1 [@squad] has 48 Wikipedia articles. We joined the paragraphs of each article back into one long document and kept the paragraph breaks.
- **COVID-QA** [@covid]. 147 full scientific articles, with questions and answers written by biomedical experts. Answers are longer than in SQuAD.
- **CUAD** [@cuad]. Commercial contracts with clauses marked by lawyers. We sampled 30 contracts from the test part. Its questions are fixed templates ("Governing Law", "Expiration Date") and make sense only inside one contract, so the search is limited to that contract. Clauses are long and are not short answers, so on CUAD we score retrieval only.

Questions were sampled once, going round the documents in turn so that no article dominates. The search for SQuAD-Long and COVID-QA runs over the whole collection.

TABLE:data

## Models

*Retrievers.* The main retriever is BGE-small-en-v1.5 [@cpack], a 384-dimension bi-encoder, with exact cosine search. We also ran BM25 [@bm25] ($k_1=1.2$, $b=0.75$) and a hybrid of the two by reciprocal rank fusion with $k=60$ [@rrf].

*Readers.* The main reader is BERT-base [@bert] fine-tuned on SQuAD v1.1, in the ONNX model zoo version, which has a published exact match of 80.7 on the SQuAD development set. It reads each piece of context in windows of 256 tokens with a stride of 64, and the span with the highest score over all windows is the answer. Scores from separate windows are not perfectly comparable [@clark], and this is the same for all strategies. We chose an extractive reader on purpose: it cannot answer from memory, so a change in its score comes from the context. As a second reader we used Qwen3-0.6B [@qwen3] in 4-bit form, a small generative model, with greedy decoding and without its thinking mode, on the first 100 questions of each QA set.

With a 256-token window centred on the gold answer, the BERT reader reaches F1 <<orc('squad','f1')>> (exact match <<orc('squad','em')>>) on SQuAD-Long and F1 <<orc('covidqa','f1')>> on COVID-QA. These are the ceilings for the tables below.

## Settings

The upper limit is $T=256$ tokens and the main budget is $B=512$ tokens. We also tested $T\in\{64,128,510\}$, overlap of 10 and 40%, semantic thresholds at the 90th and 95th percentile, and budgets of 256, 1024 and 2048 tokens. Tokens are BERT word pieces everywhere. The placebo was run for the four content-aware strategies with seeds 0 to 4. All other parts are deterministic. This makes 40 configurations. The main settings, and the margin for the equality test below, were fixed in the configuration file before the first full run.

The reported results come from an Ubuntu 20.04 server with a 16-core x86-64 processor (8 threads used), 31 GB of memory and no GPU, with Python 3.12 and OpenVINO for the neural models. The whole pipeline was also run on a second machine with two Intel Xeon cores, 8 GB of memory and bfloat16 arithmetic. Section 7.4 compares the two runs.

## Measures and statistics

*Evidence coverage* is the share of the characters of the gold span found in the context. *F1* and *exact match* are the usual token-level answer scores [@squad]. Because every strategy gets the same number of tokens, higher coverage cannot come from passing more text.

All comparisons are paired by question. Questions from one document are not independent, so we resample documents, not questions: 95% confidence intervals come from 10,000 cluster bootstrap samples, and $p$ values from 10,000 sign flips at document level. The $p$ values are corrected with the Holm method inside each family of comparisons. We give the paired effect size $d_z$. Two conditions are called equal only if the 90% interval of their difference lies fully inside ±2 points, which is the two one-sided tests procedure at the 5% level. General advice on testing in NLP is given by Dror et al. [@dror].

# Results and Analysis

## RQ1: How much does the strategy matter?

It matters a lot when the retriever is dense and chunks go up to 256 tokens (Table 3, Figure 2). Fixed-size chunking was the weakest on both QA sets. Paragraph chunking raised F1 by <<d('f1','squad','total','paragraph')>> on SQuAD-Long and by <<d('f1','covidqa','total','paragraph')>> on COVID-QA. Parent–child was best on COVID-QA, with a gain of <<d('f1','covidqa','total','parentchild')>>. Over both sets all six strategies were better than fixed-size chunking after correction (all $p_{Holm}$ < 0.001).

On contracts the picture is weaker. Coverage rose by <<d('coverage','cuad','total','paragraph')>> with paragraphs, and this was the only gain that passed the correction ($p_{Holm}$ = <<ph('coverage','cuad','total','paragraph')>>). Semantic chunking gained <<d('coverage','cuad','total','semantic')>> but stayed just outside ($p_{Holm}$ = <<ph('coverage','cuad','total','semantic')>>). With only 30 contracts the intervals are wide.

Semantic chunking did not repay its extra cost. It had to embed every sentence once more before the index could be built, which doubles the tokens that go through the encoder. Its pooled F1 was <<x('f1','semantic','paragraph')>> than plain paragraph splitting. This comparison was not planned in advance and it does not pass the correction ($p_{Holm}$ = <<p3(T[(T.metric=='f1')&(T.dataset=='all')&(T.a=='semantic')&(T.b=='paragraph')].p_holm.iloc[0])>>), so we only say that semantic chunking was not better.

TABLE:main

FIGURE:fig2_core_results|Main comparison at T = 256, B = 512 and dense retrieval. (a) Answer F1. (b) Evidence coverage. Bars are 95% cluster bootstrap intervals and dotted lines mark fixed-size chunking.

## RQ2: Where the cuts are, or how long the chunks are?

This is the main result of the paper. Table 4 and Figure 3 split each gain by Equation 2. **About half of the gain is only length.** For paragraph chunking the total of <<n('f1','all','total','paragraph')>> F1 points divides into <<n('f1','all','length','paragraph')>> points from length and <<n('f1','all','placement','paragraph')>> from placement. For recursive chunking the parts are <<n('f1','all','length','recursive')>> and <<n('f1','all','placement','recursive')>>, and for semantic chunking <<n('f1','all','length','semantic')>> and <<n('f1','all','placement','semantic')>>. So a comparison without the placebo would have credited semantic segmentation with <<n('f1','all','total','semantic')>> points, when a chunker that cuts at random, with the same lengths, already gets <<n('f1','all','length','semantic')>> of them.

Placement is still real. All four placement effects on pooled F1 were above zero after correction. On COVID-QA alone all four also passed the correction ($p_{Holm}$ from <<p3(T[(T.metric=='f1')&(T.dataset=='covidqa')&(T.family.str.startswith('placement'))].p_holm.min())>> to <<p3(T[(T.metric=='f1')&(T.dataset=='covidqa')&(T.family.str.startswith('placement'))].p_holm.max())>>), but for three of them the margin is thin and did not hold in the repeat run (Section 7.4). On CUAD no placement effect passed it.

The length effect depends on the retriever. With BM25 it disappears: for sentence, recursive and paragraph lengths the placebo is equal to fixed-size chunking within ±2 points of coverage. The placement effect stays, between <<n('coverage[bm25]','all','placement','sentence')>> and <<n('coverage[bm25]','all','placement','paragraph')>> points. This fits the view that a single dense vector loses detail as the text gets longer [@luan], while BM25 corrects for length in its formula. Length matters because of the embedding, and cut position matters for both.

TABLE:decomp

FIGURE:fig3_length_vs_placement|Splitting the gain over fixed-size chunking. Black is the total, blue the length effect, orange the placement effect. The grey band is the ±2 point margin of the equality test. Dense retrieval, B = 512.

## Does the law for cut damage hold?

Figure 4 sets the observed share of cut evidence against Equation 3. For the placebos on COVID-QA the match is close. With recursive lengths the law expects <<bl('placebo-recursive','covidqa','answer span','expected')>>% of answers to be cut and we saw <<bl('placebo-recursive','covidqa','answer span','observed')>>%. Fixed-size chunking behaves like random cutting too (<<bl('fixed','covidqa','answer span','expected')>>% expected, <<bl('fixed','covidqa','answer span','observed')>>% seen). On SQuAD-Long the law works well for the evidence sentence, but the counts for the short answers themselves are too small to judge.

On CUAD the law gives too high values: <<bl('placebo-paragraph','cuad','answer span','expected')>>% against <<bl('placebo-paragraph','cuad','answer span','observed')>>% for paragraph lengths. This is the direction we expect from an upper bound. Clauses are long, so several cuts can fall in the same clause, and many clauses are marked in more than one place, where one whole copy is enough.

Content-aware chunkers avoid most of the damage. On COVID-QA the protection rate for the answer span was <<bl('sentence','covidqa','answer span','protection')>> for sentence packing, <<bl('paragraph','covidqa','answer span','protection')>> for paragraphs and <<bl('recursive','covidqa','answer span','protection')>> for recursive chunking.

FIGURE:fig4_boundary_law|Share of evidence cut, observed against the value expected under random cuts (Equation 3). Each point is one configuration on one data set. (a) Gold answer span. (b) The full sentence or sentences around it.

## RQ3: At which stage is the answer lost?

Cut evidence is easy to imagine, and it is the usual reason given for careful chunking. It is not the main loss (Figure 5). With fixed-size chunks on COVID-QA, <<ls('covidqa','fixed','severed by a cut')>>% of the questions failed after a cut through the answer, and <<ls('covidqa','fixed','not retrieved')>>% failed because an intact chunk was there but never reached the context. On SQuAD-Long the values were <<ls('squad','fixed','severed by a cut')>>% and <<ls('squad','fixed','not retrieved')>>%.

So placement helps mostly in an indirect way. On SQuAD-Long, paragraphs and their placebo have the same chunk lengths, but the share of not retrieved questions is <<ls('squad','paragraph','not retrieved')>>% against <<ls('squad','placebo-paragraph','not retrieved')>>%. The most likely reason is that a chunk about one topic gets a clearer vector than a chunk with two halves. On COVID-QA it is different: the two are almost level in retrieval (<<ls('covidqa','paragraph','not retrieved')>>% and <<ls('covidqa','placebo-paragraph','not retrieved')>>%), and paragraphs gain by keeping longer answers whole (<<ls('covidqa','paragraph','severed by a cut')>>% severed against <<ls('covidqa','placebo-paragraph','severed by a cut')>>%). Part of this second gain is then lost again in the reader.

FIGURE:fig5_loss_stages|Where questions end at T = 256, B = 512 and dense retrieval. Shares below 7% are not labelled.

# Comparative Evaluation

## Retriever

The spread between strategies depends strongly on the retriever. With dense search the pooled F1 of paragraph chunking was <<dif('paragraph','fixed','dense')>> points above fixed-size chunking. With BM25 the same gap was <<dif('paragraph','fixed','bm25')>> points. In our setting BM25 was also the better retriever for most strategies. BM25 with plain fixed-size chunks reached a pooled F1 of <<pf('fixed','bm25')>>, which is level with dense retrieval on paragraph chunks (<<pf('paragraph','dense')>>). Someone who only tests dense retrieval would call chunking a large factor, and someone who only tests BM25 would call it a small one. Both would be right for their system.

Parent–child is the exception. It gains <<n('coverage[dense]','all','total','parentchild')>> coverage points under dense search and <<n('coverage[bm25]','all','total','parentchild')>> under BM25, where its small index units give almost nothing.

## Generative reader

GENERATOR

## Relation to earlier findings

Our numbers can be compared with earlier papers only in direction, since data and models differ. Qu et al. [@qu] reported that semantic chunking brings no steady gain over fixed-size chunking. We do see a gain over fixed-size, but around half of it is length, and there is none over paragraphs. Chauhan and Hegde [@chauhan] found that strategy explains 0.9 to 2.0% of variance in retrieval. In our grid of three strategies, four sizes, four budgets, three retrievers and three data sets, strategy explains <<eta('strategy')>>% of the variance of mean coverage, which is close to theirs. Chunk size explains <<eta('T')>>%, budget <<eta('budget')>>% and data set <<eta('dataset')>>%. A small share of variance and a gain of ten points can both be true: the variance share is averaged over retrievers and sizes for which strategy hardly matters.

## Repeat run on a second machine

The same code, data, questions and seeds were run on two machines. The arithmetic of the neural models is not the same on both, so small differences in the vectors can change the order of two close chunks, and then the answer. The BERT reader gave the same answer in <<same()>>% of the cases. Over the seven strategies in Table 3 the pooled F1 changed by at most <<repmax()>> points, and all pooled length and placement effects kept their sign and their significance.

Two things were less stable. On COVID-QA the placement effects of sentence, recursive and semantic chunking are just significant here ($p_{Holm}$ = <<ph('f1','covidqa','placement','sentence')>>, <<ph('f1','covidqa','placement','recursive')>> and <<ph('f1','covidqa','placement','semantic')>>) but were not in the repeat run (<<ph2('f1','covidqa','placement','sentence')>> for all three), so we treat them as suggestive. Only the paragraph effect held in both. The generative reader moved more: the gain of paragraph chunking was <<n('generator_f1','all','generator','paragraph')>> points here and <<n2('generator_f1','all','generator','paragraph')>> in the repeat run, and the best strategy was not the same. With 200 questions, the ranking under this reader should not be trusted.

# Ablation and Sensitivity Analysis

**Chunk size.** This was a stronger lever than the strategy (Table 6, Figure 6). Going from $T=256$ to $T=64$ raised pooled F1 of plain fixed-size chunking by <<x('f1','fixed-T64','fixed',0)>>. At $T=64$ the advantage of recursive over fixed-size chunking was <<x('f1','recursive-T64','fixed-T64',0)>> on F1, although coverage was still higher by <<x('coverage','recursive-T64','fixed-T64',0)>>. A likely reason is that with small chunks several neighbouring pieces are often fetched together, so a bad cut costs less. The best pooled F1 in this sweep was at $T=128$ with recursive or sentence chunks. Long chunks were bad for every strategy.

**Overlap.** An overlap of 10% already gave most of the gain (F1 <<ab('overlap','overlap','0.1','squad','f1')>> against <<ab('overlap','fixed','0','squad','f1')>> on SQuAD-Long and <<ab('overlap','overlap','0.1','covidqa','f1')>> against <<ab('overlap','fixed','0','covidqa','f1')>> on COVID-QA). More overlap did not help further in a clear way, and an overlap of 40% makes the index about 1.6 times larger. Bennani and Moslonka [@bennani] found no benefit from overlap. They used SPLADE, a sparse neural retriever, and we used a dense one, which could explain the difference. In our own BM25 results the overlap gain is also small and not significant.

**Semantic threshold.** The 80th percentile was better than the 90th and 95th (F1 on SQuAD-Long <<ab('semantic percentile','semantic','80','squad','f1')>>, <<ab('semantic percentile','semantic','90','squad','f1')>> and <<ab('semantic percentile','semantic','95','squad','f1')>>). A higher threshold gives fewer and longer chunks. What looks like tuning of a semantic setting is, at least partly, tuning of length.

**Budget.** The gap closes as more text is passed. Between paragraph and fixed-size chunks the difference in pooled F1 was <<bud('paragraph','256')>> points at $B=256$ and <<bud('paragraph','1024')>> at $B=1024$.

TABLE:abl

FIGURE:fig6_sweeps|Sensitivity to chunk size (a, b) at B = 512 and to context budget (c, d) at T = 256. Values are the mean of SQuAD-Long and COVID-QA with dense retrieval. F1 was not measured at B = 2048.

# Discussion

**What we learn about chunking.** Two things are hidden in the phrase "a better chunker". One is that its chunks are shorter or more varied. The other is that its cuts respect the text. Under dense retrieval both are worth about the same in our data. The first is cheap, because anyone can lower the chunk size of a fixed splitter. The second is also cheap when documents have clear paragraphs.

**What we learn about evaluation.** A study that compares chunkers with different length profiles is partly a study of chunk size. The placebo makes this visible at the price of a few more indexes, and it needs no labels and no training. We would like to see it used as a routine check when a new chunker is proposed: before we say that a method finds meaningful segments, it should beat its own lengths in random order.

**Practical advice.** These points hold for systems similar to ours, with small encoders and factual questions.

- Tune chunk size first. With a dense retriever, start near 64 to 128 tokens and not at 512.
- If the documents have paragraphs, cut at paragraphs. It costs nothing, and in our test semantic chunking was not better.
- If long chunks are needed for other reasons, cut position becomes more important, so avoid plain fixed cuts or at least add 10 to 20% overlap.
- Test BM25 or a hybrid before spending effort on a complex chunker.
- For long evidence such as contract clauses, use Equation 3 to estimate how often plain cuts would break it.

# Limitations and Threats to Validity

**Data.** The questions of SQuAD were written while looking at single paragraphs, so paragraph chunking has a natural advantage there. The gain on SQuAD-Long should be read as an upper value. COVID-QA and CUAD do not have this problem, and there the gains are smaller. All three sets have factual questions with one place of evidence in English text. Multi-hop questions, summaries, tables and scanned files are not covered.

**Models.** The embedder and both readers are small. BERT was trained on SQuAD data, although not on the development part. Stronger embedders with long input may lose less detail on long chunks, and then the length effect should shrink. Larger generators may also use wider context better. With our small generator the gains were not significant, so the main finding rests on the extractive reader and on evidence coverage, which does not depend on a reader.

**Measures.** The extractive reader looks at each piece separately, so it cannot join an answer from two neighbouring chunks. This can make cut evidence look a little worse than it would be for a generator that reads the full prompt. F1 against one reference also punishes correct answers with other wording, mainly on COVID-QA.

**Design.** The placebo keeps the lengths but also breaks sentence starts, so the placement effect contains both topic and plain grammar. The sentence packing result shows how much respecting sentences alone brings (<<n('f1','all','placement','sentence')>> points). Five seeds were used, and the standard deviation of mean F1 between seeds was at most <<sdmax()>> points on a single data set. Both runs share the same questions and seeds, so the repeat run checks the computation and not the sampling. With 30 contracts, CUAD has low power, and a missing effect there is not evidence of no effect.

**Literature.** Some large databases were not open to us, so a similar control may exist in work we did not see.

# Conclusion

We compared seven chunking strategies for RAG with equal context, and tested four of them against a placebo with the same chunk lengths in random order. Under dense retrieval and with an extractive reader, content-aware chunking raised answer F1 by <<n('f1','all','total','sentence')>> to <<n('f1','all','total','paragraph')>> points over fixed-size chunking at a limit of 256 tokens. About half of that came from chunk length alone. The other half came from where the cuts were placed, and it stayed present under BM25, where the length part was gone. Few answers were lost because a cut went through them. Most were lost because the right chunk was never found. Simple paragraph splitting did as well as semantic segmentation or better, and with chunks of 64 tokens even plain fixed-size splitting came close to the structured methods. A small generative reader showed the same direction without significance. Chunking does matter, but part of what is reported as smart segmentation is just shorter chunks.

# Future Work

Four steps follow from here. The first is to repeat the placebo test with larger embedders, long-context generators and late chunking, where the document is encoded before it is cut. The second is to add multi-hop questions, for which evidence sits in more than one chunk. The third is a placebo that keeps sentence borders and shuffles only the grouping of sentences, to separate grammar from topic. The last is to run the same control on LLM-based chunkers. They are expensive, and it is worth knowing how much of their gain is length.

# Declarations

**Data availability.** All data sets are public: SQuAD v1.1 (https://github.com/rajpurkar/SQuAD-explorer), COVID-QA (https://github.com/deepset-ai/COVID-QA) and CUAD (https://github.com/TheAtticusProject/cuad). Question-level results are supplied with the code.

**Code availability.** The complete code, settings and result files are available on GitHub: [AUTHOR TO ADD LINK].

**Funding.** This research received no external funding.

**Conflict of interest.** The authors declare that they have no conflict of interest.

**Ethics statement.** Ethics approval was not required. The study used only public text data and involved no human participants or animals.

**Author contributions (CRediT).** [AUTHOR TO FILL]

**Use of AI tools.** Claude (Anthropic; model Claude Opus 5.6) was used to search the literature, design the study, write the code, analyse the results, and draft this manuscript. The reported run was made by the first author on his own server, and the repeat run was made by Claude. DeepSeek was also used [AUTHORS TO ADD: for which task]. The authors must review the design, code, results, references and text, and take full responsibility for the content. [AUTHORS TO CONFIRM after review]. BGE-small-en-v1.5, BERT-base and Qwen3-0.6B were used as objects of the experiments, not as writing tools.
