"""The debater's LangChain face.

  BloomLLM          BLOOM (via Ollama) as a LangChain LLM, keeping BLOOM's raw </s>…<s> format
  DebateRetriever   hybrid retrieval + stance/quality scoring as a LangChain retriever
  drafter_chain     slot -> prompt -> BLOOM -> clean -> checks -> Draft (a Runnable)
  speaking_head     {"speech": "opening" | "rebuttal" | "closing", "opponent_text": ...} -> Speech
                    (a Runnable; .stream() yields one paragraph at a time)

The drafts pool (drafts.py) runs every draft through drafter_chain, so drafts can be traced
and batched like any LangChain call. The pool's loop itself stays plain Python: LangChain runs
a request and stops, while the pool keeps revising drafts in the background.
"""
from __future__ import annotations
import time
from typing import Any, Iterator
from langchain_core.callbacks import CallbackManagerForLLMRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models.llms import LLM
from langchain_core.outputs import GenerationChunk
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableGenerator, RunnableLambda
from . import config, llm


class BloomLLM(LLM):
    """BLOOMZ chat through Ollama. Prompts are plain instructions; the </s>…<s> wrap is added here."""
    model: str = config.BLOOM_MODEL
    max_tokens: int = 300
    temperature: float = 0.7
    seed: int = 0

    @property
    def _llm_type(self) -> str:
        return "bloom-ollama"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature}

    def _call(self, prompt: str, stop: list[str] | None = None, run_manager: CallbackManagerForLLMRun | None = None,
              **kw: Any) -> str:
        return llm.generate(prompt, max_tokens=kw.get("max_tokens", self.max_tokens),
                            temperature=kw.get("temperature", self.temperature), seed=kw.get("seed", self.seed),
                            model=self.model)

    def _stream(self, prompt: str, stop: list[str] | None = None, run_manager: CallbackManagerForLLMRun | None = None,
                **kw: Any) -> Iterator[GenerationChunk]:
        for piece in llm.stream(prompt, max_tokens=kw.get("max_tokens", self.max_tokens),
                                temperature=kw.get("temperature", self.temperature), seed=kw.get("seed", self.seed)):
            chunk = GenerationChunk(text=piece)
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


bloom = BloomLLM()


class DebateRetriever(BaseRetriever):
    """Evidence for one side of a motion: Wikipedia (and Scythe cards, if configured), ranked by
    hybrid retrieval, then scored for stance and quality. Each Document's metadata says how."""
    motion: str
    side: str = "pro"
    k: int = 20

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        from .engine import Debate
        from .trace import NullTrace
        d = Debate(self.motion, self.side, log=lambda *_: None, trace=NullTrace())
        args = d.retrieve()
        if query and query != self.motion:
            from .retrieval import embed
            q = embed([query])[0]
            args = sorted(args, key=lambda a: -float(a.vec @ q))[: self.k * 3]
        best = sorted([a for a in args if a.p.kind != "lead"], key=lambda a: -a.score(self.side))[: self.k]
        return [Document(page_content=a.p.text, metadata={
            "title": a.p.title, "url": a.p.url, "kind": a.p.kind, "context": a.p.context,
            "p_pro": round(a.p_pro, 3), "p_con": round(a.p_con, 3), "off_topic": round(a.p_off, 3),
            "quality": round(a.quality, 3), "evidence": a.evidence}) for a in best]


def drafter_chain(pool):
    """Runnable: Slot -> Draft (or None). The seed is the slot's attempt number, so each try differs."""
    from .speech import check, clean, cite, edit

    def prepare(slot):
        t0 = time.time()
        with pool.lock:
            slot.attempts += 1
        pool.busy_with = slot.id
        pool.emit("drafting", slot=slot.id, attempt=slot.attempts)
        return {"slot": slot, "t": t0, "text": bloom.invoke(slot.prompt, seed=slot.attempts, temperature=pool.temperature,
                                                   max_tokens=220 if slot.kind == "answer" else 280)}

    def judge(x):
        slot, raw, text = x["slot"], x["text"], clean(x["text"])
        pool.busy_with = None
        tr = pool.trace
        if not text:
            tr.detail("draft", "empty", f"{slot.id} attempt {slot.attempts}: BLOOM returned nothing usable",
                      slot=slot.id, attempt=slot.attempts, prompt=slot.prompt, raw=raw)
            return None
        text, cut = edit(text, slot.facts, slot.motion, slot.side, slot.claim)
        if not text:
            tr.detail("draft", "empty", f"{slot.id} attempt {slot.attempts}: the editor cut every sentence",
                      slot=slot.id, attempt=slot.attempts, prompt=slot.prompt, raw=raw, cut=cut)
            return None
        res = check(text, slot.facts, slot.motion, slot.side, topic_for_side=None if slot.answer_kind == "outweighs" else slot.claim)     # outweighing grants the claim
        cited = []
        if res["ok"] and slot.facts:
            text = cite(text, res, slot.facts, pool.cites)
            cited = [{"sentence_fact": int(j), "similarity": round(float(s), 3)} for j, s in zip(res["_sent_best"], res["_sent_sim"])]
        with pool.lock:
            d = pool._add_draft(slot, text, "bloom", res)
        public = {k: v for k, v in res.items() if not k.startswith("_")}
        verdict = "PASS" if res["ok"] else "fail: " + "; ".join(res["reasons"])
        tr.detail("draft", "attempt", f"{slot.id} v{d.version} (attempt {slot.attempts}, {time.time() - x['t']:.1f}s) {verdict} "
                  f"· stance {res['stance']} grounded {res['grounded']} refutes {res.get('refutes_claim', '-')} words {res['words']}"
                  + (f" · cut {len(cut)}: {cut[0]['why']}" if cut else ""),
                  slot=slot.id, label=slot.label, attempt=slot.attempts, version=d.version, seconds=round(time.time() - x["t"], 2),
                  prompt=slot.prompt, raw=raw, cut=cut, cleaned=text, checks=public, sentence_matches=cited,
                  facts=[f.p.text for f in slot.facts])
        pool.emit("draft", slot=slot.public(), draft=d.public())
        return d

    return (RunnableLambda(prepare) | RunnableLambda(judge)).with_config(run_name="bloom_drafter")


def speaking_head(debate):
    """Runnable: {"speech", "opponent_text"} -> Speech. .stream() yields paragraphs as they're ready."""
    from . import head

    def speak(x: dict):
        kind = x.get("speech", "opening")
        if kind == "opening":
            return debate.opening()
        if kind == "rebuttal":
            return debate.rebuttal(x.get("opponent_text", ""))
        return debate.closing()

    def paragraphs(inputs: Iterator[dict]) -> Iterator[dict]:
        for x in inputs:
            s = speak(x)
            for p in s.paragraphs:
                yield {"heading": p.heading, "text": p.text, "method": p.method}
            yield {"sources": [src.__dict__ for src in s.sources]}

    return RunnableLambda(speak).with_config(run_name="speaking_head"), RunnableGenerator(paragraphs).with_config(run_name="speaking_head_stream")
