# Debate harness

Make any two AI models debate, with other models as judges. Built on LangChain. The whole harness is [debate.py](debate.py).

## Setup

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run a debate

The first model argues for the motion, the second against it.

```bash
.venv/bin/python debate.py "We should ban homework" ollama:qwen3:8b human --judge ollama:qwen3:8b
```

Here you argue against Qwen. Replace `human` with any other model to watch the two debate.

Each debate is saved in `runs/` as readable Markdown and as JSON, after every speech.

## What counts as a model

| Write | To use |
|---|---|
| `ollama:qwen3:8b` | A local Ollama model |
| `"https://host/v1?key=MY_KEY#model"` | Any OpenAI-compatible server. `key=` is the *name* of an environment variable that holds your key, never the key itself. Keep the quotes. |
| `anthropic:claude-opus-5-5` | Any LangChain provider. Also install `langchain` and that provider's package, such as `langchain-anthropic`. |
| `py:module:name` | A LangChain object, or a function from text to text, in your own code |
| `"cmd:some program"` | Any program that reads a prompt on stdin and prints a speech |
| `human` | You, at the keyboard |

For example, the BLOOM model from bloom-debater, run with that project's Python:

```bash
PYTHONPATH=../bloom-debater ../bloom-debater/.venv/bin/python debate.py "We should ban homework" ollama:qwen3:8b py:debater.lc:bloom
```

## Options

| Option | Effect |
|---|---|
| `--judge MODEL` | Repeat it for a panel; the majority decides. With no judge, nobody wins. |
| `--format` | `quick` (4 speeches), `standard` (6, the default) or `ld` (Lincoln-Douglas, with cross-examination) |
| `--evidence FILE` | Give both sides and the judges the same evidence |
| `--tournament` | Every model meets every other on both sides. The motion can be a `.txt` file with one per line. An interrupted tournament resumes at the first unfinished debate. |

A tournament on paid models can get expensive. It prints the number of model calls as it starts: 3 models on 5 motions with one judge is 30 debates and about 210 calls.

## From Python

`Debate` is a LangChain Runnable, so `.invoke`, `.stream`, `.batch`, callbacks and tracing work.

```python
from debate import Debate, tournament

d = Debate(pro=any_langchain_model, con=any_function, judges=["ollama:qwen3:8b"])
result = d.invoke("We should ban homework")
print(result["winner"], result["speeches"][0]["text"])

tournament(["ollama:qwen3:8b", "anthropic:claude-opus-5-5"], ["We should ban homework"], judges=[any_langchain_model])
```

To make your own format, pass a list of `Step(side, name, words, task)`.

## How it keeps debates fair

- **Blind:** debaters and judges are never told which model is which.
- **Equal time:** a speech is cut off at its word limit.
- **One turn each:** if a model carries on and writes its opponent's speech too, that part is dropped.
- **Both sides:** in a tournament each pair swaps sides, which cancels a judge's lean toward PRO or CON.
- **Crashes don't count:** a model that fails three times stops the debate unscored, and that debate is retried the next time you run the tournament.
- **No guessed verdicts:** a judge who doesn't name a winner isn't counted, and a tied panel has no winner.

**Don't trust one judge.** In bloom-debater's tests, Qwen3-8B gave the same score to speeches that argued for the wrong side. Use two or three strong judges that aren't debating, and read some of the debates yourself.

**Very small models can't debate.** TinyLlama (1.1B) argued the same side on both sides of the motion and couldn't give a verdict as judge.

**Keep the lid open.** Local models stop when a laptop sleeps. A debate may resume when it wakes, or stop with a timeout.

## Tests

```bash
.venv/bin/python -m pytest -q
```
