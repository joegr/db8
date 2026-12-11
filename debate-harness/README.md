# Debate harness

Debates between any AI models, and people, built on LangChain and LangGraph. It supports one-on-one formats and Public Forum, with two speakers a side.

## Setup

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

For a hosted provider, also install its LangChain package, such as `langchain-anthropic`.

## Run a debate

The first model argues for the motion, the second against it:

```bash
.venv/bin/python debate.py "We should ban homework" ollama:qwen3:8b anthropic:claude-opus-5-5 --judge ollama:qwen3:8b
```

Public Forum, with a different model in each seat and you as CON's second speaker:

```bash
.venv/bin/python debate.py "We should ban homework" --format pf --pro ollama:qwen3:8b anthropic:claude-opus-5-5 --con ollama:qwen3:8b human --judge ollama:qwen3:8b
```

Each debate is saved in `runs/`, as readable Markdown and as JSON, after every turn.

## What counts as a model

| Write | To use |
|---|---|
| `ollama:qwen3:8b` | A local Ollama model, through `ChatOllama`, with a 16k-token context and thinking off |
| `anthropic:claude-opus-5-5`, `openai:...`, `google_genai:...` | Any LangChain provider, through `init_chat_model` |
| `"https://host/v1?key=MY_KEY#model"` | Any OpenAI-compatible server, through `ChatOpenAI`. `key=` names the environment variable that holds your key; no other key is ever sent there. Keep the quotes. |
| `py:module:name` | A LangChain model or Runnable, or a function from text to text, in your own code |
| `"cmd:some program"` | Any program that reads the prompt on stdin and prints its answer |
| `human` | A person. The debate pauses for them. |

For Ollama, use `ollama:` rather than its OpenAI-compatible address. That address keeps Ollama's short default context, which loses the start of a long debate.

## Formats

| `--format` | Seats | Order |
|---|---|---|
| `quick` | 1 a side | Opening and rebuttal each |
| `standard` (default) | 1 a side | Opening, rebuttal and closing each |
| `ld` | 1 a side | Lincoln-Douglas, with cross-examination |
| `pf` | 2 a side | Public Forum (below) |

**Public Forum** follows NSDA's order, with word limits at about 150 words a minute:

1. Constructive (A1, B1).
2. First crossfire (A1 and B1).
3. Rebuttal (A2, B2).
4. Second crossfire (A2 and B2).
5. Summary (A1, B1).
6. Grand crossfire (all four).
7. Final focus (A2, B2).

A is the team that speaks first: PRO unless you pass `--first con`, PF's coin toss. Crossfires alternate questions and answers, and in grand crossfire all four speakers take part. Prep time is replaced by partner notes: before each summary and final focus, the partner writes a short note to the next speaker. The other team and the judges never see it.

Judges give a winner, speaker points (25–30) for every seat, and a reason.

## Other options

| Option | Effect |
|---|---|
| `--judge MODEL` | Repeat for a panel. Judges run in parallel and the majority decides. `human` works too. |
| `--evidence FILE` | Give both teams and the judges the same evidence |
| `--tournament` | Every model meets every other on both sides, filling all its team's seats. The motion can be a `.txt` file with one per line. An interrupted tournament resumes. It prints how many model calls it will make, which matters on paid models. |

## From Python

```python
from debate_harness import Debate, tournament

d = Debate(pro=["ollama:qwen3:8b", my_chat_model], con="anthropic:claude-opus-5-5",
           judges=["ollama:qwen3:8b"], format="pf")
result = d.invoke("We should ban homework")
for kind, item in d.stream("We should ban homework"):
    ...   # "status", "speech", "question", "answer", "note", "ballot", then "result"
```

- `Debate` is a Runnable, so `.invoke`, `.stream`, `.batch`, callbacks, tags and LangSmith tracing all work. Each speech shows in a trace under its seat, such as "PRO 2 rebuttal".
- `d.graph` is the compiled LangGraph. Draw it with `d.graph.get_graph().draw_mermaid()`, or drive a person's turns yourself: the graph returns an `__interrupt__` and you resume it with `Command(resume=their_words)`.
- To make your own format, put `Speech`, `Crossfire` and `Huddle` segments in a `Format`.

## How it is built on LangChain

| Part | LangChain or LangGraph piece |
|---|---|
| Models | `ChatOllama`, `ChatOpenAI`, `init_chat_model`, or any `Runnable` |
| Prompts | `ChatPromptTemplate`, with a system and a user message |
| A debate | A LangGraph `StateGraph`: one node per speech, crossfire, note and judge. Crossfires loop through a conditional edge, and judges fan out in parallel, then join in a tally. |
| People | LangGraph interrupts, with an in-memory checkpointer |
| Retries | LangGraph `RetryPolicy`: only for empty answers, timeouts, dropped connections and busy servers. A bad request stops the debate unscored. |
| Ballots | `with_structured_output(Ballot)`, with a fallback to reading the judge's JSON from plain text, for models without structured output |

The shell around it is plain Python: the command line, saving files, and the loop over a tournament's debates.

## Fairness

- **Blind:** debaters and judges see seats, such as "PRO 2", never model names.
- **Equal time:** each turn is cut off at its word limit.
- **One voice per turn:** if a model carries on and writes another seat's turn, that part is dropped.
- **Both sides:** in a tournament each pair swaps sides, which cancels a judge's lean toward one side.
- **Crashes aren't losses:** a debate that fails is left unscored and rerun the next time the tournament resumes.
- **No guessed verdicts:** a judge that names no winner isn't counted, and a tied panel has no winner.

**Don't trust one judge.** In bloom-debater's tests, Qwen3-8B gave the same score to speeches that argued the wrong side. Use two or three strong judges that aren't debating, and read some of the debates yourself. Very small models, such as TinyLlama, can't hold a side at all.

**Keep the lid open.** Local models stop when a laptop sleeps.

## Tests

```bash
.venv/bin/python -m pytest -q tests
```
