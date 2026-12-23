# Scythe Arena

Text debates with evidence, against the computer or people you invite. Every speech is signed on its author's device and sealed on a chain that anyone can check. Speeches stay between the debaters and the judge. Only results of people against the computer are public, stored under their motion.

It runs beside the [debate harness](#with-the-debate-harness), which adds spoken rounds. One address serves both.

## Run it

You need Python 3.12, `redis-server` (`brew install redis`), and [Ollama](https://ollama.com) with `qwen3:8b` for the computer opponent and judge.

```bash
uv venv --python 3.12 .venv-both
```

```bash
uv pip install --python .venv-both/bin/python -r requirements.txt -r ../debate-harness/requirements.txt
```

```bash
.venv-both/bin/python -m scythe_arena
```

Open <http://localhost:8099/arena/> for the arena, or <http://localhost:8099/> for spoken rounds.

To let someone approve cards and add motions, after they have joined:

```bash
.venv-both/bin/python -m scythe_arena admin NAME
```

Tests: `.venv-both/bin/python -m pytest -q`

| Setting | Meaning |
|---|---|
| `PORT`, `HOST` | 8099, 127.0.0.1 |
| `ARENA_DATA` | Database and keys (`data/`). **Back up `data/keys`:** without them no record can be opened. |
| `ARENA_REDIS_URL` | A Redis of yours. Otherwise the arena starts a private one. |
| `ARENA_MODEL`, `OLLAMA_URL` | The computer's model |
| `FORWARDED_ALLOW_IPS` | Your proxy's address, if it isn't on this computer. Otherwise everyone behind it shares one sign-up limit (500 an hour). |
| `ARENA_ALONE=1` | Only the arena, at `/`, without the spoken rounds |
| `DEBATE_HARNESS` | The harness's folder, if it isn't beside this one or in `~/scratch` |

## The clock

It is Scythe's timer, kept in Redis ([clock.py](scythe_arena/clock.py)).

- The round starts when both debaters have it open. One side's time is always running, counted from start times rather than ticks.
- When a speech ends, the next side's prep runs until its first word. That holds for people and models, so a model's thinking is charged to its prep.
- With no prep left, the speech clock starts by itself. At 0:00, what is written is signed and given; with nothing written, that side loses on time.
- A tournament match opens for ten minutes. If they haven't met by then, whoever is there at the end wins it, even if the other came earlier and left. Being there means having the match open: it ends within 15 seconds of closing the page, so a dropped connection has time to come back. If neither is there, it goes to the one who came at all. If neither came, both are out, and whoever they would have met next goes through without playing. If nobody comes to the final, the tournament ends without a champion. If both came, never together, and both had left by the end, the whole tournament stops there without a champion: matches under way may finish, but they no longer count, and the rest aren't played.
- Time the server itself lost (stopped, or its computer asleep) is given back. If the model can't be reached, the round is void and counts for nobody.

Short is 3-minute speeches with 3 minutes of prep a side. Lincoln-Douglas has the NSDA's times, with 4 minutes of prep.

## Cards

A speech is a list of segments, as in Scythe: the speaker's own words, or a card's exact words at UTF-16 offsets. The server refuses a speech if any read line isn't exactly what its card says there. The computer only names the card it wants read; its marked words are then filled in from the card.

The library covers 70 motions with two kinds of card. **Evidence** is a sentence from Wikipedia with its cite; so far 14 motions have it (99 cards). **Analytics** are arguments people wrote for IBM's ArgQ data, labelled as opinion.

To cut more evidence (it picks up where it stopped), then check it, then rebuild the library:

```bash
(cd ../bloom-debater && .venv/bin/python ../debate-arena/scripts/build_library.py ../debate-arena/library)
```

```bash
.venv-both/bin/python scripts/audit_library.py
```

```bash
.venv-both/bin/python scripts/collect_library.py ../bloom-debater/data/ibm
```

The audit asks the model about each card again without saying which side it is filed under, and drops it if the answer differs. Both passes are by a small model, so expect some weak cards. "Holocaust denial should be a criminal offence", one of IBM's motions, was left out on purpose.

## The record

- Each action is an event signed with its author's Ed25519 key, naming the event before it. The stage of a debate is worked out by replaying its events, never stored.
- Each event leaves a salted hash on the chain. The chain is a line of signed blocks with Merkle roots, append-only.
- A debater can save a debate's record and give it to a judge, who can check it on the Chain page or offline. Anyone in a tournament can save its bracket's record too. Files checked together are also compared: a debate with the chain's public result, a match with its tournament's:

```bash
.venv-both/bin/python -m scythe_arena.verify chain.json tournament.json debate.json
```

**What each thing shows**

| In the record | It shows |
|---|---|
| The newest block a person's device had checked, signed with each thing they do | A chain rewritten before that block contradicts their signature. Public results carry it too, so the chain alone shows this. |
| The name and key someone joined with, sealed on the chain as a salted hash | Their key was theirs before they first used it. The chain names nobody: only records they are in open the hash. |
| Each debater's signature under how their debate ended | A device checks the finished record against what it signed and the chain it follows, then signs. Both checkers say whether both, one or neither debater's device did. |
| The organizer's signature under every entrant and their key | Nobody was added to a tournament, or given another key, after entries closed. |
| The computer judge's settings, seed and own words | The ballot is what that answer says, and the debate fixed the seed. Anyone with the record can ask again. |

To ask the computer judge again (it needs Ollama and the same model):

```bash
.venv-both/bin/python -m scythe_arena.rejudge debate.json
```

`qwen3:8b` gave the same words each time on the computer this was tried on, once for a model just loaded and once for one already in memory, so the command asks both ways. Another computer or version of Ollama may answer in other words. A different answer is a reason to look closer, not proof of cheating.

If a match can't be finished, because its stored record was damaged or the arena stopped it, the organizer can order a rematch: the same two people and sides, from the start. A match whose result was already sealed can't be replayed, and one match can have nine rematches at most. If the ninth can't be finished either, the tournament stays unfinished. Checkers name every rematch.

Records saved by earlier versions still open. The checkers say which of these things they lack.

**What it can't prove**

- **There is one server.** It writes the chain, and no other nodes can outvote it. Blocks nobody has signed for yet can still be rewritten, and so can a chain shown to someone new. A device that saw the old one refuses to sign anything more.
- **Whoever runs the server can read the debates.** Speeches are encrypted on disk and in Redis, but the server reads them to check quotes and run the computer.
- **It can leave things out.** It could withhold a debater's signature under a result, or the computer judge's working. Checkers then say it is missing, not that anyone cheated.
- **A signature under a result means "this is what I was shown".** It isn't agreement with the judge, and it comes from a page the server sent.
- **A computer judge's ballot can be asked again, not proved.** The server also adds a random salt to each event, so a determined operator could try many until the seed suits.
- **Keys aren't people.** An organizer vouches for entrants, but one person can hold several keys, and nothing here shows who is behind one. An arena could also have sealed two keys for one name; two records that disagree would show it.
- **A rematch relies on the organizer and the server.** The server could damage an unfinished match on purpose. That can't pick a winner, and the rematch shows.
- **Who won a private match** is proved by its own record, which its debaters and judge can save. Without it, a bracket has the arena's word and the debaters' signatures.
- A record whose end was cut off is still genuine as far as it goes. Both checkers say it has no result.
- The computer judge is a small local model. Rounds a person judges are recorded but don't change ratings.

## With the debate harness

[harness.py](scythe_arena/harness.py) loads the harness's quote checker and card ranking by path, so there is one copy of each. On start it also exports this library's evidence (not the analytics) as card sets for spoken rounds, one for each motion, with the same card numbers.

Formats and word limits are kept here, because sealed records are replayed against them. Accounts are separate: device keys here, email there. Spoken rounds are not sealed on the chain.

## Licences

- Wikipedia text in evidence cards: CC BY-SA 4.0, each card linking to its article.
- Analytics, from IBM Debater ArgQ-Rank-30k: CC BY-SA 3.0.

Details are in [library/ATTRIBUTION.md](library/ATTRIBUTION.md).
