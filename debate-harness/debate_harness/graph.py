"""A debate as a LangGraph StateGraph.

Each speech, crossfire turn, partner note and ballot is a node. Speakers and judges are LangChain Runnables.
Judges run in parallel. A person's turn is a LangGraph interrupt, resumed with Command(resume=their words).
Debate wraps the compiled graph as a Runnable that returns one plain dict per debate."""
from __future__ import annotations
import json, operator, re, time, uuid
from collections import Counter
from typing import Annotated, Any, Callable, Iterator, Literal, TypedDict
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt
from pydantic import BaseModel, Field
from . import evidence, meter, prompts
from .formats import FORMATS, Crossfire, Format, Huddle, Speech
from .models import HUMAN, TURN, NoAnswer, fit, label, resolve, speech_of, text_of, transient

SENTENCE_END = re.compile(r"[.!?…][\"”’')\]]*(?=\s)|\n\s*\n")      # a sentence end the model has written past


class State(TypedDict, total=False):
    motion: str
    evidence: str
    transcript: Annotated[list[dict], operator.add]      # what everyone heard
    notes: Annotated[list[dict], operator.add]           # private, within a team
    ballots: Annotated[list[dict], operator.add]
    winner: str | None


class Points(BaseModel):
    speaker: str = Field(description='A speaker, such as "PRO 1"')
    points: float = Field(description="From 25 to 30")


class Ballot(BaseModel):
    """A judge's decision."""
    reason: str = Field(description="The reason for the decision, in two to four sentences")
    pro_on_side: bool = Field(description="Did PRO argue for the motion throughout?")
    con_on_side: bool = Field(description="Did CON argue against the motion throughout?")
    points: list[Points] = Field(default_factory=list, description="Speaker points for every speaker")
    winner: Literal["pro", "con"]


def read_ballot(text: str) -> dict | None:
    """Find a verdict in whatever a judge wrote. None if there isn't one: never guess a winner."""
    for m in reversed(list(re.finditer(r"\{", text))):             # the last one is the final answer
        try:
            b = json.JSONDecoder().raw_decode(text[m.start():])[0]
        except ValueError:
            continue
        w = str(b.get("winner", "")).strip().lower()
        if w in ("pro", "con"):
            pts = b.get("points") or []
            if isinstance(pts, dict):
                pts = [{"speaker": k, "points": v} for k, v in pts.items()]
            return {**b, "winner": w, "points": pts if isinstance(pts, list) else []}
    # Not JSON, but plain enough. A judge that only repeats the instructions ("pro" or "con") has not decided.
    found = {w.lower() for w in re.findall(r"""winner["'*]*\s*(?:is|:|=)["'*\s]*(pro|con)\b(?!["'*]*\s*(?:or\b|/|\|))""", text, re.I)}
    if len(found) == 1:
        return {"winner": found.pop(), "reason": text.strip()[:600]}
    first = re.match(r"\W*(pro|con)\b[\s:.,-]*(.*)", text, re.I | re.S)          # a person typing "con, because…"
    return {"winner": first.group(1).lower(), "reason": first.group(2).strip()} if first and len(text) < 2000 else None


def ballot_from_text(out: Any) -> dict:
    b = read_ballot(text_of(out))
    if not b:
        raise NoAnswer(f"no verdict in the judge's answer: {text_of(out)[:200]!r}")
    return b


def judge_chain(model: Runnable, attempts: int, go_on: Callable[[Any], Any] = lambda x: x) -> Runnable:
    """Structured output where the model supports it, else the JSON the prompt asks for, read leniently. Two calls at
    most, each paid for: structured then plain, or plain twice. `go_on` is asked before the second (a stopped round
    must not judge again)."""
    text = RunnableLambda(go_on) | prompts.JUDGE | model | RunnableLambda(ballot_from_text)
    if isinstance(model, BaseChatModel):
        try:
            structured = prompts.JUDGE | model.with_structured_output(Ballot) | RunnableLambda(
                lambda b: b.model_dump() if isinstance(b, BaseModel) else ballot_from_text(json.dumps(b)))
            return structured.with_fallbacks([text])
        except (NotImplementedError, ValueError, TypeError):
            pass
    return text.with_retry(stop_after_attempt=min(attempts, 2), retry_if_exception_type=(NoAnswer, ConnectionError, TimeoutError))


def other(side: str) -> str:
    return "con" if side == "pro" else "pro"


def hang_up(client) -> int:
    """Shut the sockets of an httpx client's open connections. A thread blocked reading a streamed answer wakes at
    once with an error (closing the client would leave it blocked for good), and Ollama, seeing the hang-up, stops
    reading the prompt or writing the answer."""
    import socket
    n = 0
    pool = getattr(getattr(client, "_transport", None), "_pool", None)
    for conn in list(getattr(pool, "connections", []) or []):
        sock = getattr(getattr(getattr(conn, "_connection", None), "_network_stream", None), "_sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
                n += 1
            except OSError:
                pass
    return n


def http_clients(model) -> list:
    """The httpx clients a LangChain chat model talks through, so a hang-up reaches it mid-answer: Ollama's, and the
    OpenAI and Anthropic SDKs' (other models stop at their next chunk instead)."""
    out = []
    for path in (("_client", "_client"), ("root_client", "_client"), ("_client", "_client", "_client")):
        x = model
        for a in path:
            x = getattr(x, a, None)
        if x is not None and hasattr(x, "_transport") and x not in out:
            out.append(x)
    return out


class Cancelled(Exception):
    """The round was stopped mid-turn (Debate.cancel)."""


class Debate(Runnable):
    """One debate between two teams.

    pro, con   a model, or a list of models, one per speaker (see models.py for what a model can be)
    judges     models that judge; their majority decides. With none, nobody wins.
    format     a name from FORMATS, or a Format
    first      which side speaks first, where the format allows a coin toss (Public Forum)
    on_human   called with what a person needs to know when it's their turn; returns their words
    live       also stream each turn as it is written, sentence by sentence, as ("say", event) items: to speak or show
               it while the rest is still coming. What is sent is exactly the turn's final text, quotes checked.
    cards      Scythe cards (dicts with id, tag, cite, text) both teams may quote. Each turn's quotes are checked
               against them word for word, and every token is mapped to the card span it reads, or to none.
    retrieve   with cards, give each turn only the `retrieve` cards that best fit it (the motion and the last turns),
               in the turn's own message, instead of every card in the shared prompt. The prompt stays short, so a
               small local model starts speaking sooner; quotes are still checked against all the cards.
    token_map  keep, with each turn, which card span every token reads (long: most of a saved round). The counts drawn
               from it are kept either way, and evidence.token_map() makes it again from the turn's text.
    on_usage   called after every model call, judges and retries included, with its seat ("PRO 1", "judge 1") and what
               it used: {"input", "cached", "output", "estimated"} (meter.py).
    on_model   called with a turn's id before a model takes it (or a judge judges), on that turn's thread. It may wait,
               or raise Cancelled to stop the round there; the turn is then taken again when the round is resumed.

    .invoke(motion or {"motion", "evidence"}) -> dict. .stream() yields events as they happen:
    ("start", result-so-far), ("status", text), ("speech" | "question" | "answer" | "note" | "ballot", item),
    and finally ("result", result). .graph is the compiled LangGraph, to drive yourself."""

    def __init__(self, pro: Any, con: Any, judges: list = (), format: str | Format = "standard", first: str = "pro",
                 attempts: int = 3, on_human: Callable[[dict], str] | None = None, checkpointer: Any = None,
                 cards: list[dict] = (), live: bool = False, retrieve: int = 0, token_map: bool = True,
                 on_usage: Callable[[str, dict], None] | None = None, on_model: Callable[[str], None] | None = None):
        self.format = FORMATS[format] if isinstance(format, str) else format
        if first not in ("pro", "con"):
            raise ValueError("first must be 'pro' or 'con'")
        if first == "con" and not self.format.coin_toss:
            raise ValueError(f"In {self.format.title} debates PRO speaks first")
        self.first, self.attempts, self.on_human = first, attempts, on_human
        self.token_map, self.on_usage, self.on_model = token_map, on_usage, on_model
        self.side = {"A": first, "B": other(first)}
        self.models, self.labels = {}, {}
        for side, team in (("pro", pro), ("con", con)):
            team = list(team) if isinstance(team, (list, tuple)) else [team]
            if len(team) == 1:
                team *= self.format.team_size
            if len(team) != self.format.team_size:
                raise ValueError(f"{self.format.title} needs {self.format.team_size} speaker(s) a side; {side.upper()} has {len(team)}")
            for n, m in enumerate(team, 1):
                seat = f"{side.upper()} {n}"
                self.models[(side, n)], self.labels[seat] = meter.metered(resolve(m), seat, on_usage), label(m)
        self.team_label = {s: " + ".join(dict.fromkeys(v for k, v in self.labels.items() if k.startswith(s.upper()))) for s in ("pro", "con")}
        self.judge_labels = [label(j) for j in judges]
        self.judges = [meter.metered(resolve(j), f"judge {k}", on_usage) for k, j in enumerate(judges, 1)]
        self.live = live
        self.cards = {c["id"]: c for c in cards}
        self.retrieve = retrieve if cards else 0
        self.packet = evidence.packet(list(cards)) if cards and not self.retrieve else ""
        self.cancelled = False
        self.status: dict[str, str] = {}
        self.graph = self._build(checkpointer or InMemorySaver())

    def _estimate(self, model: Runnable, seat: str, prompt: Any, wrote: str):
        """Tell on_usage of a call no meter saw: a function's or a program's."""
        if self.on_usage and not isinstance(model, BaseChatModel):
            self.on_usage(seat, meter.usage(len(prompt.to_string()), len(wrote), whole=False))

    def _go_on(self, x: Any = None) -> Any:
        if self.cancelled:
            raise Cancelled()
        return x

    # ------------------------------------------------------------ building the graph

    def seat(self, team_or_side: str, n: int) -> str:
        side = self.side.get(team_or_side, team_or_side)
        return f"{side.upper()} {n}"

    def warm(self, motion: str, evidence_text: str = "") -> dict:
        """Have each local model read the round's first prompt into its cache before the round starts: exactly the
        first speech's prompt (rules, its cards, its instructions) when a model gives it, else the shared rules. The
        first turn then starts writing at once. Only for Ollama models, which can be asked for a single token."""
        from langchain_ollama import ChatOllama
        state = {"motion": motion, "evidence": evidence_text, "transcript": [], "notes": []}
        vars = {**self._vars(state, "pro", 1, ""), "turn": "Say OK."}
        seg = next((s for s in self.format.segments if isinstance(s, Speech)), None)
        if seg and isinstance(self.models[(self.side[seg.team], seg.speaker)], ChatOllama):
            side = self.side[seg.team]
            vars = self._vars(state, side, seg.speaker, prompts.SPEAK.format(name=seg.name, task=seg.task, words=seg.words),
                              self.given(state, side) if self.retrieve else [])
        took = {}
        for m in {m.model: m for m in [*self.models.values(), *self.judges] if isinstance(m, ChatOllama)}.values():
            t = time.time()
            try:
                (prompts.DEBATER | m.model_copy(update={"num_predict": 1})).invoke(vars)
                took[m.model] = round(time.time() - t, 1)
            except Exception as e:      # warming is only a head start
                took[m.model] = f"{type(e).__name__}: {e}"
        return took

    def cancel(self):
        """Stop now: hang up on any model mid-answer (the server then stops reading or writing), and fail the turn."""
        self.cancelled = True
        for m in [*self.models.values(), *self.judges]:
            for client in http_clients(m):
                hang_up(client)

    def given(self, state: State, side: str) -> list[dict]:
        """The cards for one turn: those sharing the most rare words with the motion and the last two turns."""
        recent = " ".join(e["text"] for e in state.get("transcript", [])[-2:])
        return evidence.relevant(list(self.cards.values()), f"{state['motion']} {state['motion']} {recent}", self.retrieve)

    def _evidence(self, state: State) -> str:
        return ((prompts.CARDS.format(self.packet) if self.packet else "")
                + (prompts.EVIDENCE.format(state["evidence"]) if state.get("evidence") else ""))

    def _vars(self, state: State, side: str, n: int, instruction: str, given: list[dict] = ()) -> dict:
        """Everything before `turn` is the same for every seat, so a server's prompt cache can reuse it."""
        team = [x for x in state.get("notes", []) if x["side"] == side]
        notes = prompts.NOTES.format("\n\n".join(f"[from {x['seat']}, for the {x['before']}]\n{x['text']}" for x in team)) if team else ""
        partner = f" Your partner is {side.upper()} {3 - n}." if self.format.team_size == 2 else ""
        return {"format_title": self.format.title, "motion": state["motion"],
                "cite_rule": prompts.CITE_RULE if self.cards else prompts.NO_CARDS_RULE, "evidence": self._evidence(state),
                "so_far": prompts.SO_FAR.format(render(state["transcript"])) if state.get("transcript") else "",
                "turn": (prompts.TURN_CARDS.format(evidence.packet(list(given))) if given else "") + prompts.TURN.format(seat=f"{side.upper()} {n}", SIDE=side.upper(), stance="FOR" if side == "pro" else "AGAINST",
                                            partner=partner, notes=notes, instruction=instruction,
                                            cite_turn=prompts.CITE_TURN if self.cards else "")}

    def _final(self, raw: str, words: int) -> tuple[str, bool, Any]:
        """What a turn's raw words become in the transcript: one turn only, inside the limit, quotes checked."""
        parts = [x.strip() for x in TURN.split(raw) if x.strip()]
        text, cut = fit(parts[0], words) if parts else ("", False)
        cited = evidence.scythe.cite(text, self.cards) if self.cards and text else None
        return (cited.text if cited else text), cut, cited

    def _settled(self, raw: str, words: int) -> str:
        """The start of a turn still being written that can no longer change: whole sentences, outside any open quote."""
        for m in reversed(list(SENTENCE_END.finditer(raw))):
            head = raw[:m.end()]
            if head.count("“") == head.count("”") and head.count('"') % 2 == 0:
                return self._final(head, words)[0]
        return ""

    def _generate(self, model: Runnable, run_name: str, vars: dict, words: int, say: Callable | None,
                  seat: str = "") -> tuple[str, dict, str]:
        """Stream one answer, stopping once it is well past the word limit: words nobody hears aren't worth waiting for.
        With `say`, whole sentences are passed on as they settle. Returns (raw text, speed, what was passed on)."""
        stream = (prompts.DEBATER | model).with_config(run_name=run_name).stream(vars)
        t0, first, acc, stopped, k, said, ends = time.time(), None, None, False, 0, "", 0
        try:
            for chunk in stream:
                if self.cancelled:
                    raise Cancelled()
                if first is None:
                    first = time.time() - t0
                acc = chunk if acc is None else acc + chunk
                k += 1
                if say and len(found := SENTENCE_END.findall(raw := text_of(acc))) > ends:
                    ends = len(found)
                    settled = self._settled(raw, words)
                    if settled.startswith(said) and len(settled[len(said):].split()) >= 4:
                        say(settled[len(said):])
                        said = settled
                if k % 8 == 0 and len(text_of(acc).split()) > words * 1.15 + 15:
                    stopped = True
                    break
        except Exception as e:
            if self.cancelled and not isinstance(e, Cancelled):
                raise Cancelled() from e                    # the hang-up, not a failure worth retrying
            raise
        finally:
            getattr(stream, "close", lambda: None)()        # hangs up, so the server stops generating
            if self.on_usage:
                self._estimate(model, seat, prompts.DEBATER.invoke(vars), "" if acc is None else text_of(acc))
        if acc is None:
            raise NoAnswer("the model returned nothing")
        text = speech_of(acc)
        usage = getattr(acc, "usage_metadata", None) or {}
        meta = getattr(acc, "response_metadata", None) or {}
        counted = usage.get("output_tokens") or meta.get("eval_count")
        speed = {"seconds": round(time.time() - t0, 2), "first_token_s": round(first, 2) if first is not None else None,
                 "output_tokens": counted or len(evidence.scythe.TOKEN.findall(text_of(acc))),
                 "output_tokens_estimated": not counted,     # word tokens, when the model didn't say (or was cut off)
                 "prompt_tokens": usage.get("input_tokens") or meta.get("prompt_eval_count"),
                 "cached_tokens": (usage.get("input_token_details") or {}).get("cache_read"),
                 "prompt_eval_s": round(meta["prompt_eval_duration"] / 1e9, 2) if meta.get("prompt_eval_duration") else None,
                 "stopped_early": stopped}
        return text, speed, said

    def _turn(self, side: str, n: int, run_name: str, state: State, instruction: str, words: int, ask: str,
              empty_ok=False, kind: str = "speech") -> dict:
        """One turn by one seat, by model or by person: its text, timing, and (with cards) its checked quotes."""
        model, speed, said = self.models[(side, n)], None, ""
        if model is not HUMAN and self.on_model:
            self.on_model(run_name)
        t = time.time()
        seat = f"{side.upper()} {n}"
        write = get_stream_writer() if self.live else None
        given = self.given(state, side) if self.retrieve and kind != "note" else []
        if write:
            write({"event": "turn", "id": run_name, "seat": seat, "side": side, "kind": kind, "person": model is HUMAN})
            if given:
                write({"event": "cards", "id": run_name, "seat": seat, "cards": [c["id"] for c in given]})
        say = (lambda s: write({"event": "say", "id": run_name, "seat": seat, "text": s})) if write and kind != "note" else None
        if model is HUMAN:
            team_notes = [x["text"] for x in state.get("notes", []) if x["side"] == side]
            raw = str(interrupt({"kind": "turn", "seat": seat, "ask": ask, "words": words, "notes": team_notes,
                                 "turn": kind, "cards": [c["id"] for c in given]})).strip()
            if not raw and not empty_ok:
                raw = "(no speech)"
        else:
            raw, speed, said = self._generate(model, run_name, self._vars(state, side, n, instruction, given), words, say, seat)
        text, cut, cited = self._final(raw, words) if raw else ("", False, None)
        out = {"text": text, "words": len(text.split()), "cut": cut, "seconds": round(time.time() - t, 1)}
        if given:
            out["cards_given"] = [c["id"] for c in given]
        if speed:
            out["speed"] = speed
        if say:
            out["spoken_matches_text"] = text.startswith(said)      # what was said aloud is the transcript, word for word
            rest = text[len(said):] if out["spoken_matches_text"] else ""
            if rest.strip() and model is not HUMAN:
                say(rest)
        if write:
            write({"event": "done", "id": run_name, "seat": seat})
        if cited:
            m, tmap = evidence.turn_metrics(cited.text, cited, self.cards)
            out.update(citation=m, **cited.public(), **({"token_map": tmap} if self.token_map else {}), case_markdown=cited.markdown())
        return out

    def _speech(self, i: int, seg: Speech):
        side, who = self.side[seg.team], self.seat(seg.team, seg.speaker)

        def node(state: State) -> dict:
            said = self._turn(side, seg.speaker, f"{who} {seg.name}", state,
                              prompts.SPEAK.format(name=seg.name, task=seg.task, words=seg.words), seg.words,
                              f"Your {seg.name}, as {who}. {seg.task} At most {seg.words} words.")
            return {"transcript": [{"segment": i, "kind": "speech", "side": side, "seat": who, "name": seg.name, **said}]}
        return node

    def _crossfire(self, i: int, seg: Crossfire):
        turns = seg.turns()

        def node(state: State) -> dict:
            k = sum(1 for e in state["transcript"] if e["segment"] == i)
            asker, answerer = turns[k // 2]
            a, b = self.seat(*asker), self.seat(*answerer)
            if k % 2 == 0:
                side, n, kind, words = self.side[asker[0]], asker[1], "question", seg.question_words
                instruction = prompts.ASK.format(name=seg.name, target=b, words=words)
                asked = [e["text"] for e in state["transcript"] if e["segment"] == i and e["kind"] == "question" and e["seat"] == a]
                if asked:                       # a model left to itself asks the same question again
                    instruction += prompts.ASKED.format(target=b, asked="\n".join(f"- {q}" for q in asked))
                ask = f"{seg.name}: ask {b} one short question. At most {words} words."
            else:
                side, n, kind, words = self.side[answerer[0]], answerer[1], "answer", seg.answer_words
                instruction = prompts.ANSWER.format(name=seg.name, asker=a, words=words)
                ask = f"{seg.name}: answer {a}'s question. At most {words} words."
            said = self._turn(side, n, f"{seg.name}: {self.seat(side, n)} {kind}", state, instruction, words, ask, kind=kind)
            return {"transcript": [{"segment": i, "kind": kind, "side": side, "seat": self.seat(side, n), "name": seg.name,
                                    "to": b if kind == "question" else a, **said}]}
        return node, len(turns) * 2

    def _huddle(self, i: int, seg: Huddle):
        side, who, partner = self.side[seg.team], self.seat(seg.team, seg.speaker), self.seat(seg.team, 3 - seg.speaker)

        def node(state: State) -> dict:
            said = self._turn(side, seg.speaker, f"{who} note for the {seg.before}", state,
                                         prompts.NOTE.format(partner=partner, before=seg.before, words=seg.words), seg.words,
                                         f"A private note to your partner, {partner}, before their {seg.before}. "
                                         f"At most {seg.words} words; leave it empty to skip.", empty_ok=True, kind="note")
            return {"notes": [{"segment": i, "kind": "note", "side": side, "seat": who, "before": seg.before, **said}]} if said["text"] else {}
        return node

    def _judge(self, jid: str, name: str, model: Runnable):
        chain = None if model is HUMAN else judge_chain(model, self.attempts, self._go_on).with_config(run_name=f"judge {name}")
        speakers = ", ".join(self.labels)

        def node(state: State) -> dict:
            vars = {"format_title": self.format.title, "motion": state["motion"],
                    "cite_rule": prompts.CITE_RULE if self.cards else prompts.NO_CARDS_RULE, "evidence": self._evidence(state),
                    "so_far": prompts.SO_FAR.format(render(state["transcript"])),
                    "turn": self._quoted(state) + prompts.JUDGE_TURN.format(cite_note=prompts.CITE_NOTE if self.cards else "", speakers=speakers)}
            if model is HUMAN:
                b = read_ballot(str(interrupt({"kind": "ballot", "seat": "judge", "ask": "Who won? Type pro or con, then your reason."})))
                b = b or {"winner": None, "error": "no verdict given"}
            else:
                if self.on_model:
                    self.on_model(jid)
                try:
                    b = chain.invoke(vars)
                    if self.on_usage:
                        self._estimate(model, jid, prompts.JUDGE.invoke(vars), json.dumps(b))
                except Cancelled:
                    raise
                except Exception as e:          # one judge failing is one ballot missing, not a lost debate
                    self._go_on()               # hung up on: the round was stopped, which is no failure of the judge's
                    b = {"winner": None, "error": f"{type(e).__name__}: {e}"}
            return {"ballots": [{"judge": name, **b}]}
        return node

    def _quoted(self, state: State) -> str:
        """With cards given turn by turn, the judge reads the cards the round quoted, to check the quotes against."""
        if not self.retrieve:
            return ""
        ids = dict.fromkeys(q["card"] for e in state["transcript"] for q in e.get("quotes") or [] if q.get("card") in self.cards)
        return prompts.TURN_CARDS.format(evidence.packet([self.cards[i] for i in ids])) if ids else ""

    def _build(self, checkpointer) -> Any:
        g = StateGraph(State)
        retry = RetryPolicy(max_attempts=self.attempts, retry_on=transient, initial_interval=1.0)
        ids = []
        for i, seg in enumerate(self.format.segments):
            if isinstance(seg, Speech):
                node, name, who = self._speech(i, seg), f"{self.seat(seg.team, seg.speaker)} {seg.name}", (seg.team, seg.speaker)
            elif isinstance(seg, Crossfire):
                (node, n_turns), name, who = self._crossfire(i, seg), seg.name, None
            else:
                node, name, who = self._huddle(i, seg), f"{self.seat(seg.team, seg.speaker)} note", (seg.team, seg.speaker)
            nid = f"{i:02d} {name}"
            g.add_node(nid, node, retry_policy=retry)
            if who is None or self.labels[self.seat(*who)] != "human":
                self.status[nid] = (f"{self.labels[self.seat(*who)]} is preparing the {name}" if who else f"{name} is under way")
            ids.append((nid, n_turns if isinstance(seg, Crossfire) else 0))
        g.add_edge(START, ids[0][0])
        judges = [f"judge {k + 1}" for k in range(len(self.judge_labels))]
        for k, (nid, loops) in enumerate(ids):
            after = ids[k + 1][0] if k + 1 < len(ids) else (judges if judges else END)
            if loops:
                seg_i = k

                def route(state: State, nid=nid, loops=loops, seg_i=seg_i, after=after):
                    done = sum(1 for e in state["transcript"] if e["segment"] == seg_i)
                    return nid if done < loops else after
                g.add_conditional_edges(nid, route, [nid, *(after if isinstance(after, list) else [after])])
            elif isinstance(after, list):
                for a in after:
                    g.add_edge(nid, a)
            else:
                g.add_edge(nid, after)
        for jid, name, model in zip(judges, self.judge_labels, self.judges):
            g.add_node(jid, self._judge(jid, name, model))
            self.status[jid] = f"{name} is judging"
        if judges:
            g.add_node("tally", tally)
            g.add_edge(judges, "tally")
            g.add_edge("tally", END)
        return g.compile(checkpointer=checkpointer)

    # ------------------------------------------------------------ running it

    def stream(self, input: str | dict | None, config: dict | None = None, **_) -> Iterator[tuple[str, Any]]:
        """The round's events as they happen. With input None, pick up the round whose thread_id `config` names, from
        its last finished step (give Debate a checkpointer that outlives the process): "start" then carries what was
        already said, and a turn that was cut off is taken again."""
        resuming = input is None
        config = dict(config or {})
        config["configurable"] = {**config.get("configurable", {}), "thread_id": config.get("configurable", {}).get("thread_id") or str(uuid.uuid4())}
        config.setdefault("recursion_limit", 1000)
        before = self.graph.get_state(config) if resuming else None
        if resuming and not before.values:
            raise ValueError("there is no round to resume under that thread_id")
        given = before.values if resuming else input if isinstance(input, dict) else {"motion": input}
        result = {"motion": given["motion"], "format": self.format.name, "first": self.first, "pro": self.team_label["pro"],
                  "con": self.team_label["con"], "seats": dict(self.labels), "transcript": [], "notes": [], "ballots": [],
                  "winner": None, "error": None, "evidence": given.get("evidence") or "", "cards": list(self.cards), "retrieve": self.retrieve}
        if resuming:
            result.update({k: list(given.get(k) or []) for k in ("transcript", "notes", "ballots")}, winner=given.get("winner"))
        yield "start", result
        step: Any = {"motion": given["motion"], "evidence": given.get("evidence") or "", "transcript": [], "notes": [], "ballots": [], "winner": None}
        if resuming:
            step = None                         # go on from the checkpoint; a person's turn that was open opens again
        while not resuming or before.next:
            try:
                # "tasks" says when each node starts (for progress messages); "updates" carries what it produced.
                modes = ["tasks", "updates"] + (["custom"] if self.live else [])
                for mode, data in self.graph.stream(step, config, stream_mode=modes, durability="sync"):
                    if mode == "custom":            # a turn as it is written (live=True)
                        yield "say", data
                        continue
                    if mode == "tasks":
                        if "input" in data and data["name"] in self.status:
                            yield "status", self.status[data["name"]]
                        continue
                    for node, delta in data.items():
                        if not isinstance(delta, dict):
                            continue                    # an interrupt
                        for key in ("transcript", "notes", "ballots"):
                            for item in delta.get(key, []):
                                result[key].append(item)
                                yield ("ballot" if key == "ballots" else item["kind"]), item
                        if "winner" in delta:
                            result["winner"] = delta["winner"]
            except Cancelled:           # stopped on purpose: what was said is kept, nobody wins
                result["stopped"] = True
                break
            except Exception as e:      # a crash is not a lost argument: no verdict
                stuck = self.graph.get_state(config).next
                result["error"] = f"{stuck[0][3:] if stuck else 'debate'}: {type(e).__name__}: {e}"
                break
            pending = self.graph.get_state(config).interrupts
            if not pending:
                break
            if not self.on_human:
                result["error"] = "a person's turn came, but Debate was given no on_human"
                break
            step = Command(resume=self.on_human(pending[0].value))
        result["metrics"] = evidence.metrics(result)
        yield "result", result

    def invoke(self, input: str | dict, config: dict | None = None, **kw) -> dict:
        for kind, data in self.stream(input, config, **kw):
            pass
        return data


def tally(state: State) -> dict:
    votes = Counter(b["winner"] for b in state["ballots"] if b.get("winner"))
    return {"winner": None if votes["pro"] == votes["con"] else max(("pro", "con"), key=votes.__getitem__)}


def render(transcript: list[dict]) -> str:
    """What debaters and judges see: seats, never model names."""
    out = []
    for e in transcript:
        head = (f"[{e['seat']} {e['name']}]" if e["kind"] == "speech" else
                f"[{e['name']}: {e['seat']} asks {e['to']}]" if e["kind"] == "question" else f"[{e['name']}: {e['seat']} answers]")
        out.append(f"{head}\n{labelled(e)}")
    return "\n\n".join(out)


def labelled(e: dict) -> str:
    """A turn's text with each checked quote followed by its card's number, as debaters and judges read it."""
    text, out, last = e["text"], [], 0
    for q in e.get("quotes", []):
        if q.get("marker", True):                   # its [#n] was taken off with the quote; quotes in "Card [#n] says …" keep theirs
            out += [text[last:q["end"] + 1], f" [#{q['card']}]"]
            last = q["end"] + 1
    return "".join(out + [text[last:]])
