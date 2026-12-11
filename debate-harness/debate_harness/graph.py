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
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt
from pydantic import BaseModel, Field
from . import prompts
from .formats import FORMATS, Crossfire, Format, Huddle, Speech
from .models import HUMAN, NoAnswer, fit, label, resolve, speech_of, text_of, transient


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


def judge_chain(model: Runnable, attempts: int) -> Runnable:
    """Structured output where the model supports it, else the JSON the prompt asks for, read leniently."""
    text = prompts.JUDGE | model | RunnableLambda(ballot_from_text)
    if isinstance(model, BaseChatModel):
        try:
            structured = prompts.JUDGE | model.with_structured_output(Ballot) | RunnableLambda(
                lambda b: b.model_dump() if isinstance(b, BaseModel) else ballot_from_text(json.dumps(b)))
            text = structured.with_fallbacks([text])
        except (NotImplementedError, ValueError, TypeError):
            pass
    return text.with_retry(stop_after_attempt=attempts, retry_if_exception_type=(NoAnswer, ConnectionError, TimeoutError))


def other(side: str) -> str:
    return "con" if side == "pro" else "pro"


class Debate(Runnable):
    """One debate between two teams.

    pro, con   a model, or a list of models, one per speaker (see models.py for what a model can be)
    judges     models that judge; their majority decides. With none, nobody wins.
    format     a name from FORMATS, or a Format
    first      which side speaks first, where the format allows a coin toss (Public Forum)
    on_human   called with what a person needs to know when it's their turn; returns their words

    .invoke(motion or {"motion", "evidence"}) -> dict. .stream() yields events as they happen:
    ("start", result-so-far), ("status", text), ("speech" | "question" | "answer" | "note" | "ballot", item),
    and finally ("result", result). .graph is the compiled LangGraph, to drive yourself."""

    def __init__(self, pro: Any, con: Any, judges: list = (), format: str | Format = "standard", first: str = "pro",
                 attempts: int = 3, on_human: Callable[[dict], str] | None = None, checkpointer: Any = None):
        self.format = FORMATS[format] if isinstance(format, str) else format
        if first not in ("pro", "con"):
            raise ValueError("first must be 'pro' or 'con'")
        if first == "con" and not self.format.coin_toss:
            raise ValueError(f"In {self.format.title} debates PRO speaks first")
        self.first, self.attempts, self.on_human = first, attempts, on_human
        self.side = {"A": first, "B": other(first)}
        self.models, self.labels = {}, {}
        for side, team in (("pro", pro), ("con", con)):
            team = list(team) if isinstance(team, (list, tuple)) else [team]
            if len(team) == 1:
                team *= self.format.team_size
            if len(team) != self.format.team_size:
                raise ValueError(f"{self.format.title} needs {self.format.team_size} speaker(s) a side; {side.upper()} has {len(team)}")
            for n, m in enumerate(team, 1):
                self.models[(side, n)], self.labels[f"{side.upper()} {n}"] = resolve(m), label(m)
        self.team_label = {s: " + ".join(dict.fromkeys(v for k, v in self.labels.items() if k.startswith(s.upper()))) for s in ("pro", "con")}
        self.judge_labels = [label(j) for j in judges]
        self.judges = [resolve(j) for j in judges]
        self.status: dict[str, str] = {}
        self.graph = self._build(checkpointer or InMemorySaver())

    # ------------------------------------------------------------ building the graph

    def seat(self, team_or_side: str, n: int) -> str:
        side = self.side.get(team_or_side, team_or_side)
        return f"{side.upper()} {n}"

    def _speaker_chain(self, model: Runnable, run_name: str) -> Runnable:
        return (prompts.DEBATER | model | RunnableLambda(speech_of)).with_config(run_name=run_name)

    def _vars(self, state: State, side: str, n: int, instruction: str) -> dict:
        team = [x for x in state.get("notes", []) if x["side"] == side]
        partner = f" You are {side.upper()} {n}; your partner is {side.upper()} {3 - n}." if self.format.team_size == 2 else ""
        return {"seat": f"{side.upper()} {n}", "format_title": self.format.title, "SIDE": side.upper(), "motion": state["motion"],
                "stance": "FOR" if side == "pro" else "AGAINST", "partner": partner,
                "evidence": prompts.EVIDENCE.format(state["evidence"]) if state.get("evidence") else "",
                "so_far": prompts.SO_FAR.format(render(state["transcript"])) if state.get("transcript") else "",
                "notes": prompts.NOTES.format("\n\n".join(f"[from {x['seat']}, for the {x['before']}]\n{x['text']}" for x in team)) if team else "",
                "instruction": instruction}

    def _turn(self, side: str, n: int, run_name: str, state: State, instruction: str, words: int, ask: str, empty_ok=False) -> tuple[str, bool, float]:
        """One turn by one seat, by model or by person. -> (text, cut at the limit?, seconds)"""
        t, model = time.time(), self.models[(side, n)]
        if model is HUMAN:
            team_notes = [x["text"] for x in state.get("notes", []) if x["side"] == side]
            said = str(interrupt({"kind": "turn", "seat": f"{side.upper()} {n}", "ask": ask, "words": words, "notes": team_notes})).strip()
            if not said and not empty_ok:
                said = "(no speech)"
        else:
            said = self._speaker_chain(model, run_name).invoke(self._vars(state, side, n, instruction))
        text, cut = fit(said, words) if said else (said, False)
        return text, cut, round(time.time() - t, 1)

    def _speech(self, i: int, seg: Speech):
        side, who = self.side[seg.team], self.seat(seg.team, seg.speaker)

        def node(state: State) -> dict:
            text, cut, secs = self._turn(side, seg.speaker, f"{who} {seg.name}", state,
                                         prompts.SPEAK.format(name=seg.name, task=seg.task, words=seg.words), seg.words,
                                         f"Your {seg.name}, as {who}. {seg.task} At most {seg.words} words.")
            return {"transcript": [{"segment": i, "kind": "speech", "side": side, "seat": who, "name": seg.name, "text": text,
                                    "words": len(text.split()), "cut": cut, "seconds": secs}]}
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
                ask = f"{seg.name}: ask {b} one short question. At most {words} words."
            else:
                side, n, kind, words = self.side[answerer[0]], answerer[1], "answer", seg.answer_words
                instruction = prompts.ANSWER.format(name=seg.name, asker=a, words=words)
                ask = f"{seg.name}: answer {a}'s question. At most {words} words."
            text, cut, secs = self._turn(side, n, f"{seg.name}: {self.seat(side, n)} {kind}", state, instruction, words, ask)
            return {"transcript": [{"segment": i, "kind": kind, "side": side, "seat": self.seat(side, n), "name": seg.name,
                                    "to": b if kind == "question" else a, "text": text, "words": len(text.split()), "cut": cut, "seconds": secs}]}
        return node, len(turns) * 2

    def _huddle(self, i: int, seg: Huddle):
        side, who, partner = self.side[seg.team], self.seat(seg.team, seg.speaker), self.seat(seg.team, 3 - seg.speaker)

        def node(state: State) -> dict:
            text, cut, secs = self._turn(side, seg.speaker, f"{who} note for the {seg.before}", state,
                                         prompts.NOTE.format(partner=partner, before=seg.before, words=seg.words), seg.words,
                                         f"A private note to your partner, {partner}, before their {seg.before}. "
                                         f"At most {seg.words} words; leave it empty to skip.", empty_ok=True)
            return {"notes": [{"segment": i, "kind": "note", "side": side, "seat": who, "before": seg.before, "text": text, "seconds": secs}]} if text else {}
        return node

    def _judge(self, name: str, model: Runnable):
        chain = None if model is HUMAN else judge_chain(model, self.attempts).with_config(run_name=f"judge {name}")
        speakers = ", ".join(self.labels)

        def node(state: State) -> dict:
            vars = {"format_title": self.format.title, "motion": state["motion"], "transcript": render(state["transcript"]),
                    "evidence": prompts.EVIDENCE.format(state["evidence"]) if state.get("evidence") else "", "speakers": speakers}
            if model is HUMAN:
                b = read_ballot(str(interrupt({"kind": "ballot", "seat": "judge", "ask": "Who won? Type pro or con, then your reason."})))
                b = b or {"winner": None, "error": "no verdict given"}
            else:
                try:
                    b = chain.invoke(vars)
                except Exception as e:          # one judge failing is one ballot missing, not a lost debate
                    b = {"winner": None, "error": f"{type(e).__name__}: {e}"}
            return {"ballots": [{"judge": name, **b}]}
        return node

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
            g.add_node(jid, self._judge(name, model))
            self.status[jid] = f"{name} is judging"
        if judges:
            g.add_node("tally", tally)
            g.add_edge(judges, "tally")
            g.add_edge("tally", END)
        return g.compile(checkpointer=checkpointer)

    # ------------------------------------------------------------ running it

    def stream(self, input: str | dict, config: dict | None = None, **_) -> Iterator[tuple[str, Any]]:
        given = input if isinstance(input, dict) else {"motion": input}
        config = dict(config or {})
        config["configurable"] = {**config.get("configurable", {}), "thread_id": config.get("configurable", {}).get("thread_id") or str(uuid.uuid4())}
        config.setdefault("recursion_limit", 1000)
        result = {"motion": given["motion"], "format": self.format.name, "first": self.first, "pro": self.team_label["pro"],
                  "con": self.team_label["con"], "seats": dict(self.labels), "transcript": [], "notes": [], "ballots": [],
                  "winner": None, "error": None, "evidence": given.get("evidence") or ""}
        yield "start", result
        step: Any = {"motion": given["motion"], "evidence": given.get("evidence") or "", "transcript": [], "notes": [], "ballots": [], "winner": None}
        while True:
            try:
                # "tasks" says when each node starts (for progress messages); "updates" carries what it produced.
                for mode, data in self.graph.stream(step, config, stream_mode=["tasks", "updates"]):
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
        out.append(f"{head}\n{e['text']}")
    return "\n\n".join(out)
