# BLOOM Debater

A modern rebuild of IBM's Project Debater on a laptop. It uses retrieval-augmented generation (RAG) with BLOOM as the writer, a spaCy + BLOOM argument graph, and frontlines that are drafted ahead of time and revised in the background (the Multiple Drafts model). Scythe can serve as the evidence library.

The research and the design reasoning are in [docs/ANALYSIS.md](docs/ANALYSIS.md).

## How it works

```
motion ─► topic expansion ─► Wikipedia (paced, cached) + Scythe cards + IBM crowd-argument leads
        ─► hybrid retrieval: BM25 + MiniLM embeddings, fused by reciprocal rank
        ─► argument mining: fine-tuned DeBERTa stance (pro / con / off-topic) + MiniLM quality + evidence cues
        ─► argument graph: spaCy concepts and cause→effect links (rules, plus BLOOM through spaCy-LLM's REL task),
                           support/attack edges from the stance model, Scythe "answers" links as human-written frontlines
        ─► slots: our case themes + the other side's likely positions × answer types
                  (evidence, link turn, outweighs)
        ─► drafts pool: an instant extractive draft per slot; a background BLOOM drafter keeps writing better
                        versions where they matter most; every draft is checked in code
        ─► speaking head: when it's our turn, probe the pool with what was just said, take the winners,
                          deliver them as "They say / We disagree / Because / Therefore"
```

**What checks each BLOOM draft:** an editor first cuts sentences that talk about the task, contradict the evidence, argue the other side, or use names, numbers or quotes that no single source contains. What remains must be at least half grounded in the evidence, argue our side according to the stance model, and not repeat itself. Answers (except "outweighs") must also contradict the claim they answer. A draft that fails is kept but never spoken. A slot with no passing draft quotes its evidence directly, the way Project Debater did.

**How good is it?** Not clearly better than BLOOM alone, on a small test with a coarse judge: openings scored 3.25 against 3.12 (Project Debater's scored 3.50). Read the speeches before trusting them: evidence is cited but does not always support the point it sits under. See [Results](docs/ANALYSIS.md#9-results).

## Setup (macOS, Apple Silicon)

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python torch transformers sentence-transformers scikit-learn pyarrow fastapi "uvicorn[standard]" httpx pytest sentencepiece spacy spacy-llm langchain-core "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

```bash
ollama pull hf.co/RichardErkhov/cmarkea_-_bloomz-7b1-mt-sft-chat-gguf:Q5_K_M
```

IBM's datasets (CC-BY-SA 3.0 and CDLA-Permissive-2.0) go in `data/ibm/`; `scripts/train_scorers.py` lists the files it reads. Train the two classifiers (about 20 minutes on an M3; unload BLOOM first with `ollama stop`):

```bash
.venv/bin/python scripts/train_scorers.py quality stance
```

## Run

```bash
.venv/bin/uvicorn debater.server:app --port 8077
```

Open http://localhost:8077. Enter a motion, pick a side and click **Prepare**. The first preparation on a topic takes about 2 minutes, because Wikipedia limits anonymous clients to 10 requests a minute; after that it's cached. Then:

- **Opening**: the speaking head gives the case.
- Type your speech on the left. As you type, the drafts queue re-ranks: the frontlines that answer you rise.
- **Rebut my speech**: the head answers your main claims.
- **AI opponent speaks**: a second debater takes the other side, using the same evidence.

Optional settings:

| Variable | Effect |
|---|---|
| `WIKI_CONTACT` | An email or URL of your own. Wikipedia's limit for identified clients is 200 requests/minute instead of 10. |
| `SCYTHE_URL`, `SCYTHE_TOKEN` | Use a Scythe team server's cards as evidence, its `answers` links as frontlines, and save speeches back as a case. |
| `BLOOM_MODEL` | Another Ollama model name, such as the 3B chat BLOOMZ. |

## Logs

Every debate writes a folder under `runs/`:

- `debate.md`: the run as a readable account, speech by speech and card by card.
- `trace.jsonl`: every event in full, including each card's scores, each prompt, BLOOM's raw output, and why each draft passed or failed.

In the page, tick **Log every card and draft** for the detailed live log, or open **Full trace**. In a terminal, set `DEBATER_LOG=debug`.

## LangChain

Everything is available through `debater.lc`:

```python
from debater.engine import Debate
from debater.lc import BloomLLM, DebateRetriever, speaking_head

docs = DebateRetriever(motion="We should subsidize preschool", side="pro").invoke("long-term earnings")
d = Debate("We should subsidize preschool", "pro").prep()
head, head_stream = speaking_head(d)
speech = head.invoke({"speech": "opening"})
for para in head_stream.stream({"speech": "rebuttal", "opponent_text": "Preschool is too expensive…"}):
    print(para)
```

The drafter (`drafter_chain`) is a LangChain Runnable: slot → prompt → `BloomLLM` → clean-up → checks → draft. The pool that keeps calling it in the background is ordinary Python, because LangChain runs one request and stops.

## Tests and evaluation

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python scripts/evaluate.py calibrate opening rebuttal --motions 8
```

The evaluation first checks the judge (Qwen3-8B) against IBM's crowd ratings. It then rates our speeches alongside IBM's own Project Debater, GPT-2 and human-expert speeches on the same motions. Crowd arguments written for the motion being tested are kept out of the knowledge base during the evaluation. An interrupted run resumes where it stopped. Results go to `results/`; they are discussed in [docs/ANALYSIS.md](docs/ANALYSIS.md#9-results).
