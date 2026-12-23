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

## Evidence and citations: Scythe cards

Give the debaters Scythe cards to quote. Use a folder of card files, as in a team's record (`cards/<n>.md`):

```bash
.venv/bin/python debate.py "We should ban mass surveillance" ollama:qwen3:8b ollama:qwen3:8b --judge ollama:qwen3:8b --format pf --cards cards/surveillance
```

Or use a team's Scythe server: `--scythe`, with `SCYTHE_URL` and `SCYTHE_TOKEN` set. Both teams get the same 12 most relevant cards (`--card-limit`).

Citations work the way Scythe's case editor reads cards. The code is bloom-debater's [`debater/scythe.py`](../bloom-debater/debater/scythe.py), shared by both projects.

- **Debaters quote a card word for word,** marked like this: `“exact words” [#12]`.
- **Every quote is checked against the card.** If the words are exact, or differ only in spacing, quote marks or case, they count. If a few words differ (90% similar or more), the card's real words replace the model's. Anything else is thrown out: its words stay in the speech as the speaker's own claim, and the quote is counted as one no card holds.
- **One to one:** each turn's `token_map` lists every token of the text. A quoted token gives its card and the UTF-16 range of that exact token in the card; any other token gives no card. Tests check that each mapped range reads back as the same token.
- **Scythe-ready:** each turn's `case_markdown` writes its quotes as Scythe read lines, `[“words”](/#/cards/12?words=33-60)`, which a Scythe server accepts into a case.
- **The other team and the judges see each quote with its card number.** Judges are told that quoted words were checked and everything else is the speaker's own.

**Metrics,** per turn, per seat, per team and for the whole round, printed as a table and saved in the JSON:

| Metric | Meaning |
|---|---|
| Tokens, quoted from cards | Tokens in the turn, and how many read a card's exact words |
| Quotes: exact, normalized, repaired | Quotes that matched as written, after evening out spacing and quote marks, or after the card's words replaced a few of the model's |
| Quotes no card holds | Quotes thrown out |
| Numbers without a card | Numbers in the speaker's own words that appear in none of the cards: a check for invented statistics |
| Seconds, tokens/s, first token | Speed of each turn |

To make cards from Wikipedia pages bloom-debater has already fetched (no network):

```bash
.venv/bin/python scripts/cards_from_wikipedia.py surveillance Snowden --out cards/surveillance
```

## Speaking and listening

```bash
.venv/bin/python debate.py "We should ban mass surveillance" ollama:qwen3:8b human --format pf --cards cards/surveillance --speak --listen
```

**`--speak`** reads every turn aloud as it is written, in a different voice for each seat. It uses [Kokoro-82M](https://huggingface.co/mlx-community/Kokoro-82M-bf16), about 330 MB, run on this Mac with MLX.

- A turn starts being spoken once its first sentence is written, and the next turn is written while this one is heard. A 600-word speech takes under a minute to write and four to say, so after the first sentence listeners only wait when a model is slower than speech.
- What is said is the transcript, word for word. Sentences are passed on only once they can't change: whole, outside any open quote, within the word limit, and with their quotes already checked against the cards. Each turn records `spoken_matches_text`.
- The round is saved as audio (`.m4a`, or `.wav` without ffmpeg) with WebVTT captions (`.vtt`), so the recording and the transcript line up sentence by sentence.
- `--speak silent` keeps the timing without sound, and `--speak none` only makes the recording. `--voice-speed 1.2` speaks faster.

**`--listen`** lets a person speak their turns instead of typing. It uses [Whisper large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo), about 1.6 GB, also local.

- The microphone is cut into phrases at the speaker's pauses, and each phrase is transcribed while they say the next. Words appear about a second behind the voice, and the whole turn is ready a fraction of a second after they press Enter.
- To quote a card aloud, say "card 941 says, quote, an electronic police state, end quote". It is written `Card [#941] says, “an electronic police state”` and checked like any other quote.
- The first time, macOS asks to let your terminal use the microphone.

Both models are fetched once from Hugging Face, as safetensors only.

## Debating live in the browser

A Django server runs rounds and a web page follows them: you hear the models, speak or type your turns, and watch each turn's quotes checked against the cards as it happens.

```bash
.venv/bin/python server/manage.py runserver 127.0.0.1:8765 --noreload
```

Open <http://localhost:8765> in Chrome, Safari or Firefox. Choose a motion and format, put yourself in a seat, then start. The browser asks for the microphone the first time you speak. (`--noreload`: otherwise editing a file restarts the server and ends a live round.)

**One local model, given cards turn by turn.** The server runs one quantized model on this computer: `qwen3:8b` in Ollama (4-bit, Q4_K_M) unless `DEBATE_MODEL` names another. No other model client is reachable from the page. Each seat is that model or you.

Rather than every card in every prompt, each turn gets the few cards that best fit it: by default 4 of the 40 cards most relevant to the motion, chosen by the motion and the last two turns. They go in the turn's own message, after the part every seat shares, so Ollama's prompt cache still covers the rules and the transcript. Quotes are still checked against all 40. The judge reads only the cards the round quoted. A first speech's prompt is about 900 tokens this way, not 2,000.

**Hearing it start quickly**
- The model loads when the server starts and stays loaded (`DEBATE_KEEP_ALIVE`, 30 minutes).
- While you fill in the form, the model already reads the first speech's prompt, so on Start the first speech begins writing at once.
- The moderator's voice names each speech and cross-examination as it begins, before the model has written a word.
- Until the first sentence comes, the status line counts the seconds the model has been reading.

Measured on a MacBook Air (M3) on battery in Low Power Mode, where qwen3:8b writes about 4 tokens a second: the first sound came 3.7 s after Start, and the first sentence of the speech was playing at 6.9 s. Without the per-turn cards or the warm-up, nothing could be heard for over 45 s. Plugged in, the model writes 2–3 times faster.

**Stop** hangs up on Ollama mid-prompt or mid-sentence. The round ends within half a second, with what was said saved and recorded.

**The page**
- Each model turn appears sentence by sentence as it's written, and is heard a sentence at a time. The sentence being heard is underlined.
- When the turn is done, its text settles with each checked quote underlined. Click a quote, or its card number, to open the card at exactly those words.
- On your turn a panel opens at the foot of the page, with a clock and a microphone level. The microphone waits until the last sentence has been heard. Whisper writes down what you say as you pause; check it, change anything misheard, and send. (Or type.)
- A finished round shows the verdict, the citation and speed table, the spoken timings, and the recording with captions. Past rounds are under **Rounds**; the files are the same ones the command line writes in `runs/`.

**If the server stops mid-round,** you can go on from where it was, as long as Redis is running:

```bash
brew install redis
brew services run redis
```

(`brew services start redis` also starts it whenever you log in. Homebrew's Redis answers only this computer, and includes the search and JSON modules LangGraph needs. Other builds need Redis 8 or later.)

- An open page waits for the server and then offers **Resume**. So does **Rounds**, for any round that was cut off.
- The finished turns stand, and the turn under way starts again: a sentence half written, or speech you hadn't sent, is lost. Words typed on a page you left open are still in the box.
- The recording covers the whole round, before and after.
- Redis holds a round only while it's unfinished: the request that started it, its cards, its event log, the sentences spoken, and LangGraph's checkpoint. They're deleted when the round ends, because `runs/` has it, and expire after a week if nobody resumes it.
- Without Redis, rounds run just the same but can't be resumed, and the form says so. If Redis stops mid-round, the round goes on.
- Redis writes to disk every few minutes, so a power cut can lose the latest turns.

**How it's built.** The server is laid out like Scythe's: Django with [Django Ninja](https://django-ninja.dev) for a typed API at `/api/`, and the web app (plain HTML, CSS and JavaScript modules, no build step) served from `web/` on the same origin.

| Scythe | Here |
|---|---|
| `scythe_site/` settings, URLs, `web.py` serving the app | `server/debate_site/`: settings from the environment, `web.py` |
| `scythe/api.py` NinjaAPI and exception handlers | `server/arena/api.py` |
| `scythe/routers/*`, `schemas.py` | `server/arena/routers/` (catalog, cards, debates), `schemas.py` |
| the record (git) store | `server/arena/store.py`: rounds as files in `runs/` |
| live rounds that wait on the service for the next change | `server/arena/live.py`: a round's numbered event log, streamed as server-sent events |
| (Scythe has nothing like it) | `server/arena/memory.py`: an unfinished round's copy in Redis |
| `frontend/src/lib`, `pages`, `components`, hash routes | `web/js/lib`, `pages`, `components`, routes `#/`, `#/rounds`, `#/debates/<id>` |

**A live round** runs on its own thread. Everything it does goes into the round's event log, numbered from 0:

- a turn starting, and each sentence as it's written;
- each sentence's audio;
- each finished turn, with its quotes;
- your turn coming up;
- the result.

The page follows the log with `GET /api/debates/<id>/events?after=<n>`, so a reload or a second tab picks up where it left off. The page sends back:

- your microphone, as 16 kHz PCM in quarter-second pieces (`POST …/mic`, then `…/mic/done`);
- your turn's text (`POST …/answer`);
- when each sentence starts playing (`POST …/played`), which is how the round measures how long listeners sat in silence.

One round runs at a time, because the models and voices share the GPU. The model, the voice and Whisper load when the server starts.

**Safety**
- The server answers only localhost (`ALLOWED_HOSTS`), and only to requests carrying its page's `X-Debate` header. Set `DEBATE_TOKEN` to require a bearer token instead.
- A request can only choose `human` or the server's one model. Never another client, a command or a Python path: those are for the command line.

**Settings** (environment): `DEBATE_MODEL` (`ollama:qwen3:8b`), `DEBATE_KEEP_ALIVE` (`30m`), `DEBATE_RUNS`, `DEBATE_CARDS` (one folder per card set), `DEBATE_WEB_ROOT`, `DEBATE_ARENA_URL` (links the page to the arena, when that app is served beside this one), `DEBATE_TOKEN`, `OLLAMA_URL`, `DEBATE_REDIS_URL` (`redis://127.0.0.1:6379/0`; empty to do without), `DEBATE_PRELOAD=0`, and `DEBATE_DEMO=1`. The demo setting adds canned models that stream instantly, for working on the page without a GPU.

**Tests:** `cd server && ../.venv/bin/python -m pytest -q tests`. Those for resuming start a Redis of their own, and one kills a server mid-speech; they're skipped if Redis isn't installed.

## Practice rounds for Scythe teams

With `DEBATE_TEAM_TOKEN` set, the server also takes rounds from [Scythe](https://github.com/joegr/scythe-web) teams, whose members debate a model from their team's own cards on Scythe's pages (`server/arena/teams.py`).

- **No accounts here.** A team's server signs a ticket for each member with the shared token. One kind, which only the team's server holds, starts, reads and deletes rounds. The other, which the member's browser holds, follows one round and takes turns in it.
- **The cards come with the round** and stay with it. They are in no card set, and no one else's round sees them.
- **Nothing is kept for long.** The team's server deletes a round here once it's saved in the team's record or let go. One that is neither goes after `DEBATE_TEAM_KEEP_DAYS` (2).
- **The model** is the first in `DEBATE_MODELS`, and the judge the first in `DEBATE_JUDGE_MODELS`. With `DEBATE_TTS=none` and `DEBATE_STT=none`, rounds are text only.

`service.toml`, at the top of this repo, is what Scythe's deploy reads: one machine with SQLite on its own disk, up to `DEBATE_ROUNDS_HERE` (12) rounds at once, no Redis, Postgres or bucket. `server/start.sh alone` is that machine's command: it brings the tables up to date, then serves. Its spending limits need the model's prices in `DEBATE_MODELS`.

**Settings:** `DEBATE_TEAM_TOKEN` (needs `DEBATE_ACCOUNTS=1`), `DEBATE_TEAM_ORIGINS` (a pattern for the teams' addresses; by default `https://scythe-team-<name>.<SCYTHE_DOMAIN>`), `DEBATE_TEAM_KEEP_DAYS`, `DEBATE_ROUNDS_HERE`.

## Running at scale

The same server also runs as a public service: hundreds of rounds at once, any model provider, hosted voices, and accounts. Nothing in it is tied to one cloud. It needs Postgres, Redis (core commands only, not a cluster) and, with more than one machine, an S3-compatible bucket.

```
browser ──HTTPS──> web (uvicorn, stateless, any number)        Postgres: accounts, rounds, usage
                     │ start, answer, mic, stop → Redis          Redis: the queue, leases, each round's log
                     │ live feed ← each round's log in Redis      bucket: sentence audio, recordings
                     ▼
                   worker (any number, dozens of rounds each) ──> the model provider, the speech provider
```

**One image, three commands** (`Dockerfile`, `server/start.sh`):
- `server/start.sh web`: the page and the API. Live feeds are async, so an open page costs no thread. Scale on open connections.
- `server/start.sh worker`: takes rounds from the queue and runs each on its own thread, since they wait on hosted APIs, not this machine. Scale on the queue: `/healthz` reports how many rounds are `waiting` and `running`, and how many `workers` are up.
- `server/start.sh setup`: once per release, before the rest. It makes the database tables, LangGraph's checkpoint tables, and the bucket when `DEBATE_S3_CREATE=1`.

**On one computer**, with the demo models and voice (no keys needed):

```bash
docker compose up --build
```

Open <http://localhost:8000> and make an account. `docker compose up --scale worker=4` adds workers.

**On Fly**, `fly.toml` is modelled on Scythe's: web and worker process groups, `/healthz` checks, and a release command for setup. Its comments list the `fly secrets` to set. Any platform that runs a container with environment variables works the same way.

**What survives what**
- **A worker dies.** Its leases lapse after `DEBATE_LEASE_S` (15 s), and other workers resume its rounds from their checkpoints. Finished turns stand; the turn under way starts again.
- **A worker is stopped** (a deploy, SIGTERM). It hands its rounds back at once.
- **A web server dies.** Pages reconnect to another and carry on from the last event they had.
- **Too many rounds.** Past `DEBATE_MAX_ROUNDS`, rounds wait in line, and the page shows their place.

**Accounts** (`DEBATE_ACCOUNTS=1`, modelled on Scythe's): an email and password give a bearer token. Each person sees only their own rounds. Emails are kept as a keyed digest plus an encrypted copy. `DEBATE_SIGNUP=invite` admits only people with a code from `python server/manage.py create_invite`. `python server/manage.py createsuperuser` makes a staff account, which can make invites, set someone's rounds a day, and close accounts.

**Limits, per person:** `DEBATE_ROUNDS_PER_DAY` (20) and `DEBATE_LIVE_PER_PERSON` (1).

**Limits, per round:**
- model tokens, `DEBATE_TOKENS_PER_ROUND` (400,000); past it, the round ends;
- characters spoken by the voice, `DEBATE_VOICE_CHARS_PER_ROUND` (60,000); past it, the round goes on in text;
- minutes of a person's speech written down, `DEBATE_LISTEN_MINUTES_PER_ROUND` (40); past it, they type.

**What a round costs, and what stops it.** The server keeps its own tally of every hosted call, judges included: the provider's token counts, or an estimate for a call cut short, times the list price. It reads no cloud bill and knows nothing of hosting costs, free tiers or discounts, so check it against your provider's usage page. `python server/manage.py debate_spend` prints a day's spending, or a round's by its id.
- `DEBATE_USD_PER_ROUND` (1): past it, the round ends. `DEBATE_USD_PER_DAY_EACH` (5) and `DEBATE_USD_PER_DAY` (100, for everyone together): past either, rounds pause and none start until midnight UTC. `0` removes a limit.
- **Nobody watching.** With no page open on it for `DEBATE_AWAY_S` (60), a round pauses; noticing that a page has gone can take another half minute. So does one whose person leaves their turn open for `DEBATE_TURN_MINUTES` (15). The page says why, and Resume goes on from there.
- **One turn ahead.** Models write no more than one turn ahead of what is being heard (`DEBATE_PACE=0` lets them run on).
- **Muted.** While no page plays sound, a voice that costs money keeps quiet. The recording lacks those parts and shows them as captions.
- **One judge** unless you choose more: each one reads the whole round.
- These apply to rounds that cost money or run on workers. A free round on your own computer runs as before.

An entry in `DEBATE_MODELS` or `DEBATE_JUDGE_MODELS` can carry settings: `name=spec;in=0.75;cached=0.075;out=4.50;reasoning=off`, with prices in dollars per million tokens. A model whose price isn't known is counted at a high one, so a limit is never passed unseen.

**Rate limits:** sign-in attempts are limited per address and per account, starting rounds per person, and the microphone has its own budget. Behind an edge that writes the caller's address (Fly: `DEBATE_CLIENT_IP_HEADER=Fly-Client-IP`), limits use that; otherwise they use the socket's peer, never a header a caller could write.

**What leaves the server.** Before a round starts, the page lists them: the round's words go to the model providers in `DEBATE_MODELS`; a spoken turn goes to the speech-to-text service; the models' turns go to the text-to-speech service. Recordings stay in your bucket and are served only to their owner.

**Postgres connections.** Each process holds at most `DEBATE_DB_POOL` (8) for Django. A worker also holds up to `DEBATE_PG_POOL` (8) for checkpoints. Keep (web servers + workers) × 16 under the database's limit, or put a pooler such as PgBouncer in front.

**Settings for scale**, on top of those under [Debating live in the browser](#debating-live-in-the-browser):
- `DEBATE_RUN_ROUNDS=workers`
- `DATABASE_URL`, `DEBATE_CHECKPOINTS=postgres`
- `DEBATE_REDIS_URL`, `DEBATE_REDIS_PREFIX`
- `DEBATE_S3_BUCKET`, `DEBATE_S3_ENDPOINT`, `DEBATE_S3_REGION`, and `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
- `DEBATE_MODELS`, `DEBATE_JUDGE_MODELS`, `DEBATE_MAX_TOKENS`, and each provider's own key variable
- `DEBATE_TTS` / `DEBATE_STT` (`google` or `demo`), and `GOOGLE_APPLICATION_CREDENTIALS` (or `GOOGLE_APPLICATION_CREDENTIALS_JSON` in the container)
- `DEBATE_MAX_ROUNDS`, `DEBATE_WORKER_ROUNDS`, `DEBATE_LEASE_S`
- `DEBATE_ACCOUNTS`, `DEBATE_SIGNUP`, `DEBATE_TOKEN_DAYS`, `DEBATE_FIELD_KEY`, `SECRET_KEY`, `ALLOWED_HOSTS`, `DEBATE_CLIENT_IP_HEADER`
- the limits above, `DEBATE_TTS_PRICE` and `DEBATE_STT_PRICE` (known for Google's), `DEBATE_DB_POOL`, `DEBATE_PG_POOL`, `DEBATE_REDIS_TIMEOUT` (10 s)

`server/debate_site/settings.py` describes each one. Secrets come only from the environment.

**Load test.** `scripts/load_test.py` starts its own Redis, Postgres and MinIO, two web servers and four workers, exactly as the image runs them. It starts 300 rounds from 10 accounts and follows every live feed. Along the way it SIGKILLs a worker, SIGKILLs a web server, and SIGTERMs another worker. Then it checks that every round finished exactly once, every page got every event once and in order, and every round was saved with its recording.

```bash
.venv/bin/python scripts/load_test.py
```

It prints how long rounds waited for a worker, how late events reached pages, and each process's memory and CPU. `--rounds`, `--workers`, `--webs` and `--no-kill` change the run.

## Speed

- **One shared prompt.** Every prompt in a round, for debaters and judges alike, is the same up to the newest turn in the transcript, and only its last lines say whose turn it is and what to do. Ollama keeps the last prompt cached, so each turn reads only what's new. In a measured round, later turns read 3,000 to 7,500 prompt tokens in 1 to 3 seconds; the first, cold, read 2,000 in 11.
- **Warm start.** While the voices load, each Ollama model is loaded and reads the rules and cards, so the first turn doesn't wait for that.
- **Streaming with an early stop.** The harness hangs up once a turn is well past its word limit, because words past the limit aren't heard.
- **Measured.** Each turn records its seconds, time to first token, output tokens and tokens per second, plus the prompt tokens Ollama actually read. With `--speak`, the round records when each turn's first sound came, and how long listeners heard nothing while a model was still writing.
- **Retrieving cards is not the slow part.** Loading 1,028 card files takes 0.06 s and ranking them 0.02 s.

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
- `cards=` gives both sides Scythe cards. Add `retrieve=4` to give each turn only the 4 that best fit it, as the web server does. `d.warm(motion)` has local models read the first speech's prompt ahead of time. `d.cancel()`, from another thread, stops the round mid-turn: the result has `"stopped": True`.
- `checkpointer=` takes any LangGraph checkpointer. With one that outlives the process, `d.stream(None, {"configurable": {"thread_id": id}})` picks a round up from its last finished step.

## How it is built on LangChain

| Part | LangChain or LangGraph piece |
|---|---|
| Models | `ChatOllama`, `ChatOpenAI`, `init_chat_model`, or any `Runnable` |
| Prompts | `ChatPromptTemplate`, with a system and a user message |
| A debate | A LangGraph `StateGraph`: one node per speech, crossfire, note and judge. Crossfires loop through a conditional edge, and judges fan out in parallel, then join in a tally. |
| People | LangGraph interrupts, with an in-memory checkpointer; the web server also copies each checkpoint to Redis |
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
