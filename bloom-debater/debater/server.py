"""Web interface: run with  .venv/bin/uvicorn debater.server:app --port 8077

Events (preparation log, new drafts, probes, speeches) stream to the page over Server-Sent Events.
"""
from __future__ import annotations
import asyncio, json, queue, threading, time, uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from .engine import Debate
from .scythe import Scythe

app = FastAPI(title="BLOOM Debater")
STATIC = Path(__file__).parent / "static"


class Session:
    def __init__(self, motion: str, side: str, use_scythe: bool, exclude_same_topic: bool):
        self.id = uuid.uuid4().hex[:8]
        self.subscribers: list[queue.Queue] = []
        self.history: list[dict] = []
        self.status = "preparing"
        self.speeches: list[dict] = []
        sc = Scythe() if use_scythe else None
        self.us = Debate(motion, side, scythe=sc, exclude_same_topic=exclude_same_topic, log=self.log)
        self.us.trace.detail_sink = lambda m: self.publish({"event": "trace", "message": m})
        self.them: Debate | None = None
        self.us.pool.listeners.append(lambda e: self.publish({**e, "who": "us"}))
        self.busy = threading.Lock()

    def publish(self, event: dict):
        event = {**event, "t": round(time.time(), 2)}
        if event["event"] in ("log", "trace", "speech", "status"):
            self.history.append(event)
        for q in list(self.subscribers):
            q.put(event)

    def log(self, msg: str):
        self.publish({"event": "log", "message": str(msg)})

    def prep(self):
        try:
            self.us.prep()
            self.status = "ready"
            self.publish({"event": "status", "status": "ready", "graph": self.us.graph.to_dict(60), "trace": str(self.us.trace.dir),
                          "timings": {k: round(v, 1) for k, v in self.us.timings.items()}})
        except Exception as e:                       # surface the failure on the page
            self.status = "failed"
            self.publish({"event": "status", "status": "failed", "error": f"{type(e).__name__}: {e}"})

    def opponent(self) -> Debate:
        """An AI opponent on the other side, sharing our retrieved evidence."""
        if self.them is None:
            other = "con" if self.us.side == "pro" else "pro"
            self.them = Debate(self.us.motion.text, other, log=lambda m: self.log(f"[opponent] {m}"))
            self.them.trace.detail_sink = lambda m: self.publish({"event": "trace", "message": f"[opponent] {m}"})
            self.log(f"[opponent] trace: {self.them.trace.dir}")
            self.them.args = self.us.args
            from .graph import build
            self.them.graph = build([a for a in self.them.args if a.p_off < 0.5])
            self.them._case_slots()
            self.them._frontline_slots()
            self.them.pool.listeners.append(lambda e: self.publish({**e, "who": "them"}) if e["event"] in ("draft", "drafting") else None)
        return self.them


SESSIONS: dict[str, Session] = {}


class NewDebate(BaseModel):
    motion: str = Field(min_length=5, max_length=300)
    side: str = Field(pattern="^(pro|con)$")
    use_scythe: bool = False
    exclude_same_topic: bool = False


class Speak(BaseModel):
    speech: str = Field(pattern="^(opening|rebuttal|closing)$")
    who: str = Field("us", pattern="^(us|them)$")
    opponent_text: str = Field("", max_length=20000)


class Probe(BaseModel):
    text: str = Field("", max_length=20000)


def get(sid: str) -> Session:
    if sid not in SESSIONS:
        raise HTTPException(404, "No such debate.")
    return SESSIONS[sid]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"cache-control": "no-cache"})


@app.get("/api/health")
def health():
    from . import config, llm
    try:
        llm.generate("Say OK.", max_tokens=3, temperature=0)
        bloom = "ok"
    except Exception as e:
        bloom = str(e)
    return {"bloom": bloom, "model": config.BLOOM_MODEL, "stance_model": config.STANCE_MODEL.exists(),
            "quality_model": config.QUALITY_MODEL.exists(), "scythe": bool(Scythe().configured)}


@app.post("/api/debates")
def create(body: NewDebate):
    s = Session(body.motion, body.side, body.use_scythe, body.exclude_same_topic)
    SESSIONS[s.id] = s
    threading.Thread(target=s.prep, daemon=True).start()
    return {"id": s.id, "motion": s.us.motion.text, "side": s.us.side}


@app.get("/api/debates/{sid}")
def state(sid: str):
    s = get(sid)
    return {"id": s.id, "status": s.status, "motion": s.us.motion.text, "side": s.us.side,
            "slots": s.us.pool.snapshot(), "flow": s.us.flow, "speeches": s.speeches,
            "busy": s.us.pool.busy_with, "sources": [x.__dict__ for x in s.us.pool.cites.sources]}


@app.get("/api/debates/{sid}/events")
async def events(sid: str):
    s = get(sid)
    q: queue.Queue = queue.Queue()
    s.subscribers.append(q)

    async def stream():
        try:
            for e in s.history:
                yield f"data: {json.dumps(e, default=str)}\n\n"
            while True:
                try:
                    e = await asyncio.to_thread(q.get, True, 15)
                    yield f"data: {json.dumps(e, default=str)}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            s.subscribers.remove(q)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/debates/{sid}/probe")
def probe(sid: str, body: Probe):
    """Re-rank our drafts against what the opponent is saying (sent as they type)."""
    s = get(sid)
    if s.status != "ready":
        return {"slots": []}
    s.us.pool.probe(body.text)
    return {"slots": s.us.pool.snapshot()[:15]}


@app.post("/api/debates/{sid}/speak")
def speak(sid: str, body: Speak):
    s = get(sid)
    if s.status != "ready":
        raise HTTPException(409, "Still preparing.")
    with s.busy:
        d = s.us if body.who == "us" else s.opponent()
        t = time.time()
        sp = {"opening": d.opening, "closing": d.closing}.get(body.speech)
        speech = sp() if sp else d.rebuttal(body.opponent_text)
        out = {**speech.to_dict(), "who": body.who, "seconds": round(time.time() - t, 1)}
    s.speeches.append(out)
    s.publish({"event": "speech", "speech": out})
    return out


@app.get("/api/debates/{sid}/trace")
def trace(sid: str, last: int = 200, stage: str | None = None, markdown: bool = False):
    """The debate's trace: the last `last` events (optionally one stage), or the readable debate.md."""
    from fastapi.responses import PlainTextResponse
    s = get(sid)
    d = s.us.trace.dir
    if markdown:
        return PlainTextResponse((d / "debate.md").read_text(encoding="utf-8"), media_type="text/markdown")
    lines = (d / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(x) for x in lines]
    if stage:
        events = [e for e in events if e["stage"] == stage]
    return {"dir": str(d), "total": len(lines), "events": events[-last:]}


@app.post("/api/debates/{sid}/scythe-case")
def to_scythe(sid: str):
    """Save our speeches to the team's Scythe as a case (needs SCYTHE_URL and SCYTHE_TOKEN)."""
    s = get(sid)
    sc = Scythe()
    if not sc.configured:
        raise HTTPException(400, "Set SCYTHE_URL and SCYTHE_TOKEN to save to Scythe.")
    body = "\n\n".join(f"## {x['kind'].title()}\n\n{x['text']}" for x in s.speeches if x["who"] == "us")
    srcs = "\n".join(f"{x.n}. [{x.title}]({x.url})" for x in s.us.pool.cites.sources)
    return sc.save_case(f"{s.us.motion.text} ({s.us.side}), drafted by BLOOM Debater", f"{body}\n\n## Sources\n\n{srcs}")
