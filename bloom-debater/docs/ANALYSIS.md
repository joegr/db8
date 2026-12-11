# IBM Project Debater: analysis, and a plan for rebuilding it with RAG and BLOOM

## 1. What Project Debater was

IBM Research began Project Debater in 2012. Its goal was an AI that could hold a live, competitive debate with an expert human on a motion it had not seen before. It debated in public three times:

| Date | Motion | Opponent | Result |
|---|---|---|---|
| 18 Jun 2018, San Francisco | We should subsidize space exploration | Noa Ovadia (2016 Israeli national champion) | In a snap poll, most of the audience said Debater enriched their knowledge more |
| 18 Jun 2018, San Francisco | We should increase the use of telemedicine | Dan Zafrir | Scientific American: Debater won one of the two 2018 debates and nearly tied the other |
| 11 Feb 2019, Intelligence Squared US | We should subsidize preschools | Harish Natarajan (record holder for debate competition wins) | Narrowly lost the audience vote (about 800 people in the hall) |

**Format.** Each side gets 15 minutes of preparation with no internet access. Debater searched only its own stored corpus during that time. Speeches alternate: a 4-minute opening, a 4-minute rebuttal, then a 2-minute closing.

The full write-up is Slonim et al., *An autonomous debating system*, Nature 591, 379–384 (2021). Nature's site was behind a login for every fetch I tried. The architecture below therefore comes from IBM's own API paper (Bar-Haim et al., 2021) and IBM's blog, cross-checked against secondary accounts (DeepLearning.AI, Scientific American). Where only a secondary source supports a detail, I say so.

## 2. Architecture

Debater was a **pipeline of separately built components**, not one end-to-end model. That was a deliberate choice: each piece could be trained, measured and fixed on its own. It had four main modules.

### 2.1 Argument mining (offline indexing, then online search)
- **Corpus:** about 400 million newspaper articles from LexisNexis, around 10 billion sentences.
- **Index:** at the sentence level. Each sentence is indexed by its words, the Wikipedia concepts it mentions (via IBM's fast rule-based wikifier, about 20× faster than TagMe), its named entities, and lexicons such as sentiment words. Queries are templates, for example "<PERSON> … that … <CONCEPT> … <SENTIMENT-WORD>". Such a query finds sentences where a named source takes a position on a concept.
- **Topic expansion:** the motion's concept is expanded to related concepts, which can be consistent or contrastive. For a motion on the two-party system, Debater also searches for arguments about multi-party systems and flips their stance.
- **Classifiers** (BERT-based in the released API versions):

  | Service | Training data | Reported result |
  |---|---|---|
  | Claim detection | 90K labelled sentences | — |
  | Claim boundaries | 52K labelled sentences | — |
  | Evidence detection (studies, expert opinion) | 200K labelled sentences | Precision 0.95 on the top 40 candidates |
  | Pro/con stance | 400K labelled sentences, expanded with consistent and contrastive concepts | Accuracy 0.92 |
  | Argument quality | ~27K crowd-labelled arguments | Pearson 0.52, Spearman 0.48 on IBM-Rank-30k |

### 2.2 Argument knowledge base (AKB)
A hand-curated store of **principled arguments**: recurring lines that apply across many motions (freedom of choice, harm to the vulnerable, slippery slope, and so on). It also held their counter-arguments, plus quotes, analogies and examples. A classifier assigns a new motion to the relevant classes, which gives Debater reasoning that is not tied to particular news sentences.

### 2.3 Argument rebuttal
The opponent's speech is transcribed by Watson Speech to Text. Before the debate, Debater gathers "leads": arguments the other side is likely to make, mined for the opposite stance and taken from the AKB. It then matches what the opponent actually said against those leads. According to DeepLearning.AI, the matching used LSTMs, hand-written rules and logistic regression. When a lead matches, Debater answers with the counter-arguments it holds for it.

### 2.4 Debate construction
Debater removes near-duplicate arguments, clusters the rest into themes, names each theme (via its common-theme extraction service), and selects the best arguments in each. It lightly rephrases them, adds connecting text, and orders everything into a speech with an introduction and a roadmap ("I will discuss three issues…"). Text-to-speech then delivers it. IBM's narrative-generation API (§2.5) does the same steps over a supplied set of arguments.

### 2.5 The API decomposition (2021)
IBM later released the parts as 12 services: wikification, concept relatedness, clustering (sIB), common-theme extraction, claim detection, claim boundaries, evidence detection, argument quality, pro/con stance, key point analysis (RoBERTa-large, F1 0.77), narrative generation, and a sentence-level Wikipedia index. Narrative generation works in five steps:
1. Select high-quality arguments on the requested side.
2. Run key point analysis over them.
3. Pick the most prominent key points.
4. Build one paragraph per key point from its best arguments.
5. Rephrase lightly and add connecting text.

## 3. How well it worked

IBM published the human ratings from its opening-speech evaluation in the `ibm-research/debate_speeches` dataset: 948 speeches, each rated 1–5 by about 15 crowd raters on whether it is "a good opening speech supporting the topic". The table below is computed from that file:

| Source | Speeches (motion set 1) | Mean rating | Mean words |
|---|---|---|---|
| Human expert | 154 | **4.18** | 711 |
| **Project Debater** | 78 | **4.01** | 373 |
| Arg-Human2 (ablation pipeline) | 78 | 3.64 | 573 |
| Arg-GPT2 | 78 | 3.40 | 611 |
| Speech-GPT2 (GPT-2 fine-tuned on speeches) | 78 | 3.21 | 616 |
| Arg-Search | 78 | 3.12 | 602 |
| Summit (summarisation baseline) | 78 | 2.95 | 624 |

On the second motion set (36 motions), Debater averaged 4.05 and the 10 human expert speeches averaged 3.87. The Arg-* rows are pipeline variants from the Nature paper. I could not read the paper, so I don't describe exactly what each changed.

**Lessons**

1. **Retrieval and selection beat generation.** GPT-2 fine-tuned on real speeches scored worst among the generators. Debater mostly *quoted* real evidence and still nearly matched human experts, with speeches half their length.
2. **Stance and quality classifiers carried the system.** A wrong-stance sentence in a speech is fatal, so stance accuracy (0.92) mattered more than eloquence.
3. **Rebuttal was the weak point.** Commentators found Debater awkward in the back-and-forth. Matching a live opponent to pre-mined leads covers only what was anticipated.
4. **Coherence across a speech** was weaker than sentence quality. Critics found the speeches felt like a series of quotes.
5. **The cost was huge:** a team of dozens, six or more years, a commercial news corpus, and hundreds of thousands of labelled sentences.

## 4. What changes in 2026

Two recent systems show the modern shape of the problem:

- **Agent4Debate (2024)** splits the work across Searcher, Analyzer, Writer and Reviewer agents built on large LLMs. Removing the Searcher (the retrieval step) caused the largest drop in its source-use score.
- **R-Debater (AAMAS 2026)** keeps a debate memory tagged with argumentation schemes. It retrieves by keyword match, then reranks with embeddings, then filters by scheme quality, and checks each draft with a judge-and-revise loop. Removing the scheme annotations dropped its score from 0.83 to 0.53. It was the most important component.

Both used GPT-4o or Claude-class models, and both relied on an LLM as judge. **Neither tested a model as small as BLOOM-7B.** For a weak generator, lesson 1 matters even more: retrieval, filtering and checks done in code have to do most of the work.

## 5. The target model: BLOOM

BLOOM (BigScience, 2022) is an open multilingual model family released under the RAIL license.

- **BLOOMZ** is BLOOM fine-tuned on many short tasks (xP3). It is accurate on short tasks but notoriously writes short answers. Its own authors recommend enforcing a minimum generation length.
- I use **`cmarkea/bloomz-7b1-mt-sft-chat`**, which is BLOOMZ-7b1-mt further tuned on about 0.9B tokens of chat dialogue (French and English). It writes paragraphs instead of one-liners. Its prompt format is `</s>{prompt}<s>`. Training used up to 2,048 tokens of context.
- It runs locally as a 6 GB Q5_K_M GGUF file through Ollama (llama.cpp), at about **15 tokens per second on an M3**.

**What a 7B model from 2022 cannot be trusted with:** facts from memory, holding a stance over many sentences, long-range structure, and judging its own output. **What it can do:** turn 3–5 supplied evidence sentences into one fluent paragraph that argues a stated side.

## 6. Design: Debater's pipeline with modern parts

The principle: **keep Debater's modular pipeline.** Replace the parts that needed IBM-scale resources with modern equivalents that fit on a laptop. Use BLOOM only where fluency matters, and gate every BLOOM output with a check written in code.

| Project Debater | This rebuild | Why |
|---|---|---|
| 400M-article LexisNexis index | Live Wikipedia search, cached locally, split into sentences | Free, citable, current; prep time stays in minutes |
| Word/concept index with template queries | **Hybrid retrieval**: BM25 plus dense MiniLM embeddings, fused by reciprocal rank | Modern RAG standard; BM25 catches exact names, embeddings catch paraphrase |
| Topic expansion | Rules derived from the motion (concept, consistent and contrastive variants) plus Wikipedia's own search | Debater's main idea, without its concept graph |
| BERT claim/evidence/stance services | **Fine-tuned DeBERTa-v3 NLI cross-encoder** (pro / con / off-topic) plus evidence cues (numbers, studies, named experts) | One model does relevance and stance; trained on IBM's open data |
| Argument-quality BERT | **Fine-tuned MiniLM cross-encoder** on IBM-Rank-30k | Direct replacement, same benchmark |
| Argument knowledge base | IBM's 30k crowd arguments (71 topics) indexed as *argument leads*, kept out of evaluation on the same motion | A stand-in for principled arguments; I don't cite them as evidence |
| Key point analysis + clustering | Deduplicate by embedding, agglomerative clustering, rank themes by summed argument score | Same job, no extra model |
| Rephrase + connecting text | **BLOOM writes each theme's paragraph** from numbered evidence. Two drafts per theme, each scored by code for grounding, stance, repetition and length. If every draft fails, fall back to Debater-style extractive text | Use BLOOM's fluency without trusting it |
| Rebuttal leads + LSTM matching | Find the opponent's claims with the stance model. Retrieve counter-evidence for each, score it as *contradicting that claim* with the same model, and have BLOOM write the reply | Handles claims nobody anticipated, not just leads mined beforehand |
| Watson STT/TTS | Typed input; the browser speaks the speech | Nothing is sent to a cloud service |

**Citations.** Each sentence of a generated paragraph is matched to its closest evidence sentence and gets a `[n]` marker when the match is close enough. Every source shows with its title and link, so a reader can check any claim.

## 6a. The knowledge base was the weak point: frontlines and Multiple Drafts

Project Debater's argument knowledge base was written by hand. Its rebuttal could only answer "leads" mined before the round. Anything the opponent said outside those leads got a weak, generic reply, and that is where commentators found it awkward. This rebuild changes two things.

**1. The knowledge base is built per motion from a graph, and can come from a team's own evidence.**
- spaCy (`en_core_web_sm`, the model Scythe indexes with) pulls out concepts: noun phrases and entities, normalised by lemma.
- Cause→effect links ("preschool *increases* graduation rates") come from two sources. A verb lexicon over spaCy phrases covers every sentence. BLOOM, through spaCy-LLM's `spacy.REL.v1` task, covers the strongest evidence.
- The stance model judges pairs of related claims and adds *supports* and *contradicts* edges.
- **Scythe** is an existing debate card cutter built on spaCy and a knowledge graph. With it, the graph also holds human-cut cards and the `answers` links a team made between them. Those links are human-written frontlines, so they come first.

**2. Rebuttal uses frontlines, drafted ahead of time and revised in the background.**

*Frontlines* in debate theory (Snider, *Code of the Debater*) are briefs written against the arguments you expect, indexed by the argument they answer. Snider's rules:
- Mix evidence and analysis, and put the best answer first.
- Use the full range of answers: no link, no impact, non-unique, link turn, impact turn. (This system uses only three kinds; see §9.4.)
- Never run a link turn and an impact turn together, and never contradict your own case.
- In the round, refute in four steps: *They say / We disagree / Because (numbered) / Therefore*.

Here, the other side's likely positions are clusters of opposing claims in the graph. Each position gets one **slot** per answer type.

*Dennett's Multiple Drafts model* (*Consciousness Explained*, 1991) gives the control structure. Many drafts of content are written in parallel and keep getting edited, and no central place holds a final version. What gets reported depends on when and how the system is **probed**. What becomes conscious is whatever has enough influence ("fame in the brain") to shape what the mouth says next. In this system:

| Dennett | This system |
|---|---|
| Parallel drafts, continual editing | Every slot gets an instant extractive draft. A background BLOOM drafter keeps adding versions where an improvement is worth most (salience × room to improve, discounted by attempts). Nothing is ever final. |
| No Cartesian theater | No module assembles "the" speech ahead of time. The speech is whatever wins when the head speaks. |
| Probes | The opponent's speech, even while it is still being typed, re-scores every slot's salience by how well it answers what was said. |
| Fame | Spoken drafts are spent. Their concepts gain weight, so later drafts that build on them rise, and drafts that would contradict what was said are held back. |

The **speaking head** probes once per opposing claim and takes the best answers from the matching frontline, keeping answer types distinct and avoiding contradictory turns. It delivers them in Snider's four steps. A claim no frontline covers is answered live: a new slot, drafted on the spot, which joins the pool for later speeches.

**Tooling.** BLOOM is a LangChain `LLM` (`BloomLLM`). The drafter is a LangChain Runnable chain, and the speaking head is a Runnable that streams paragraphs. Retrieval is a LangChain retriever. The pool's background loop stays plain Python, because LangChain and LangGraph run one request and stop, while this pool keeps revising until something probes it. The server is FastAPI, which streams pool events to the page as Server-Sent Events.

## 7. Build plan

| Phase | Output | Pass condition |
|---|---|---|
| 0. Research | This document | Facts traced to sources (§10) |
| 1. Scorers | `scripts/train_scorers.py` → `models/stance`, `models/quality` | Within reach of IBM's numbers on IBM's held-out test topics (stance 0.92 acc, quality 0.52 / 0.48) |
| 2. Retrieval | `motion.py`, `corpus.py`, `retrieval.py` | 100+ relevant evidence sentences per motion during prep |
| 3. Mining | `mining.py` | Selected arguments are on the requested side (stance model agrees) |
| 4. Construction | `speech.py` | ~400–600-word opening speech with intro, roadmap, 3 themes, conclusion and citations |
| 4a. Scythe | `scythe.py` | Cards as evidence, `answers` links as frontlines, speeches saved as a case with exact-words quotes |
| 5. Graph, frontlines, drafts | `graph.py`, `spacy_rel.py`, `frontlines.py`, `drafts.py`, `head.py`, `lc.py` | Frontline slots exist before the round; the speaking head names and answers the opponent's actual claims |
| 6. Interface | `server.py`, `static/index.html` | Full debate in a browser: prep → opening → your speech → rebuttal → closing |
| 7. Evaluation | `scripts/evaluate.py` | Same judge scores this system, BLOOM alone, Debater, GPT-2 and human experts on the same motions; the judge is first checked against IBM's human ratings |
| 8. Tests | `tests/` | Logic tests run without models; one integration test runs a real prep |

**Evaluation.** A local judge (Qwen3-8B, a different model family from the one being judged) rates every speech with IBM's own question. Before its scores count, I measure how well it agrees with IBM's crowd ratings on 60 of IBM's rated speeches. On top of that, retrieval is ablated: BLOOM alone vs the full system, same model and same motions. If the knowledge base holds crowd arguments on the motion being judged, they are excluded. In the run below, none of the 8 motions had any. Results are in §9.

## 8. Risks

| Risk | Mitigation |
|---|---|
| BLOOM drifts to the wrong side | Stance model checks every paragraph; rejected drafts fall back to extractive text |
| BLOOM invents facts | An editor cuts sentences with names or numbers that no single source contains, or that contradict the source; the rest of the draft must be mostly grounded. It does not catch everything (§9.3) |
| Wikipedia is neutral in tone and has fewer op-ed claims than news | Crowd-argument leads supply the claims; Wikipedia supplies the evidence |
| An LLM judge is biased | Check it against human ratings first; report agreement, not just scores |
| 2,048-token training context | One paragraph per call, with at most 5 evidence sentences |

## 9. Results

Run on 10 December 2026: 8 motions from IBM's second motion set for openings, 4 for rebuttals. Raw scores and every speech are in `results/`.

**In short:** the evaluation does not show that retrieval makes BLOOM's speeches better. The full system and BLOOM alone are within noise on openings and tied on rebuttals. The judge is too coarse to settle it, and reading the speeches shows why.

### 9.1 The trained scorers

| Scorer | Test | This system | IBM |
|---|---|---|---|
| Stance | Pro/con accuracy, IBM's test topics | 0.969 | 0.92 (different test set) |
| Stance | Accuracy on IBM's Wikipedia claims | 0.908 | — |
| Stance | Pro/con/off-topic accuracy | 0.958 | — |
| Quality | Pearson / Spearman | 0.48 / 0.45 | 0.52 / 0.48 |

### 9.2 Scores

**Can the judge be trusted?** Partly. On 60 of IBM's rated speeches, Qwen3-8B agrees with the crowd at Spearman 0.68. Some of that is telling good *sources* from bad ones; within a source it is 0.51. On the 21 IBM speeches in this test it is 0.43 (p = 0.054). It also runs lower than the crowd, so its scores can be compared with each other but not with the ratings in §3.

**Openings** (1–5):

| Speech | Judge | IBM crowd, same speeches | Mean words |
|---|---|---|---|
| Human expert (5 motions) | 4.00 | 3.89 | 700 |
| Project Debater | 3.50 | 4.06 | 460 |
| **This system** | **3.25** | — | 468 |
| BLOOM alone | 3.12 | — | 292 |
| GPT-2 | 2.25 | 3.61 | 574 |

- Against BLOOM alone: 2 wins, 1 loss, 5 ties (Wilcoxon p = 1.0). That is no measurable difference.
- Against Project Debater: 0 wins, 2 losses, 6 ties. Eight motions are too few to call that equal.
- Against GPT-2: 6 wins, 2 ties.

**Rebuttals:** every one scored 3, ours and BLOOM's alike, so the score says nothing. The judge was never calibrated on rebuttals, because IBM published no ratings for them.

### 9.3 What reading the speeches shows

This is my own reading, and I knew which system wrote which.

**The judge misses things that should decide a debate:**
- BLOOM alone argued *for the other side* in 3 of its 4 rebuttals (landfills, pardons, blood donation), and hedged in the fourth. All four scored 3.
- BLOOM alone invents evidence: hospital studies in India, a Civil War filibuster. The judge has no way to know, and citations are stripped before judging so that all speeches look alike.

**Our speeches have real faults, which the judge also missed:**

| Fault | Example |
|---|---|
| Wrong sense of the word | The filibuster opening cites 19th-century military "filibusters" such as William Walker |
| Retrieved evidence that does not support the point | A policy on gay men donating blood, under "there are sufficient plasma donors" |
| Answers that do not answer | All three blood-donation rebuttals; two conclude that donation is unsafe in pregnancy, which nobody raised |
| Undercutting our own side | "The debate remains unresolved"; industry profiteering conceded while defending pardons |
| Prompt residue | "Sure! Here's what I would say in my favor of the motion" |
| Bad headings and cut-off text | "filibusters allows Senators and senators", "from 4.4 million units in 2006–2007 to 9." |

**Coverage and speed.** The rebuttals answered 2–3 of 8 detected claims (the limit is 3) and took 18–42 s to start speaking. Preparing and drafting an opening averaged 490 s, over half of Project Debater's 15 minutes. BLOOM wrote 18 of the 22 case points; the other 4 quote sources directly.

### 9.4 What BLOOM can and cannot do

- **It can** turn supplied evidence into a readable paragraph, and argue that "our case outweighs" when handed our facts.
- **It cannot** write no-link, non-unique or no-impact answers. It repeats the opponent and agrees, and when given worked examples it copies them. So those three kinds were removed. Frontlines now use evidence, link turn and outweighs.
- **It cannot** judge relevance, even as yes or no. Code and the stance model do that.

This bears out lesson 1 in §3: what limits these speeches is mostly *which* evidence gets chosen. The stance model confirms that a sentence is on our side, but nothing confirms that it supports the particular point above it or answers the particular claim below it.

### 9.5 What would help most

1. **Check that evidence supports its own point,** with the entailment model. This is the biggest fault above.
2. **Resolve word senses** before retrieval, so "filibuster" means the Senate kind.
3. **A better test:** blind side-by-side human ratings, or a stronger judge asked separately about side, relevance and support. The 8 motions here have now been read, so any fix must be tested on others.
4. **Clean up text:** prompt residue, headings, sentences cut at a decimal point.

Not tested: a real Scythe server (only a mock), and the BLOOM half of the graph's relation extraction (off by default).

## 10. Sources

- Slonim et al., *An autonomous debating system*, Nature 591 (2021): https://doi.org/10.1038/s41586-021-03215-w (abstract and secondary coverage only; full text was behind a login)
- Bar-Haim et al., *Project Debater APIs: Decomposing the AI Grand Challenge* (2021): https://arxiv.org/abs/2110.01029
- IBM Research blog, *AI learns the art of debate* (2018): https://research.ibm.com/blog/ai-debate
- Scientific American, *An IBM AI debates humans, but it's not yet the Deep Blue of oratory* (2021): https://www.scientificamerican.com/article/an-ibm-ai-debates-humans-but-its-not-yet-the-deep-blue-of-oratory/
- DeepLearning.AI, The Batch, *Up for debate*: https://www.deeplearning.ai/the-batch/up-for-debate-2
- Project Debater wiki entry: https://en.wikipedia.org/wiki/Project_Debater
- IBM debating datasets: https://research.ibm.com/haifa/dept/vst/debating_data.shtml and https://huggingface.co/datasets/ibm-research/debate_speeches, `argument_quality_ranking_30k`, `claim_stance`
- Gretz et al., *A Large-scale Dataset for Argument Quality Ranking* (2020): https://arxiv.org/abs/1911.11408
- Agent4Debate, *Can LLMs Beat Humans in Debating?* (2024): https://arxiv.org/abs/2408.04472
- R-Debater (AAMAS 2026): https://arxiv.org/abs/2512.24684
- Muennighoff et al., *Crosslingual Generalization through Multitask Finetuning* (BLOOMZ): https://arxiv.org/abs/2211.01786
- Model cards: https://huggingface.co/bigscience/bloomz-7b1, https://huggingface.co/cmarkea/bloomz-7b1-mt-sft-chat
- MediaWiki API etiquette and rate limits: https://www.mediawiki.org/wiki/API:Etiquette, https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits
- Snider, *The Code of the Debater* (frontlines, answer types, four-step refutation): https://uvm.edu/~debate/dcpdf/acs_textbooks/Codeofthedebater_v01%20copy.pdf
- Multiple Drafts model: https://en.wikipedia.org/wiki/Multiple_drafts_model; Dennett, *Consciousness Explained* (1991) and *Sweet Dreams* (2005)
- spaCy-LLM (REL task, custom models): https://spacy.io/api/large-language-models
- Hi-ArG and AKReF argument-graph schemas: https://arxiv.org/abs/2506.00713
