"""BLOOM inside spaCy, through spaCy-LLM: effect relations for the argument graph.

The pipeline is en_core_web_sm (as Scythe indexes with), then `debate_concepts`, which marks the
sentence's concepts as CONCEPT entities, then spaCy-LLM's `spacy.REL.v1` task. That task asks
BLOOM which concept INCREASES or DECREASES which, one JSON line per relation, and keeps only the
lines that parse.

It costs a BLOOM call per sentence, so graph.py runs it on the strongest evidence only and keeps
the fast lexicon rules for the rest. Each edge records which method found it.
"""
from __future__ import annotations
from functools import lru_cache
from typing import Iterable
from spacy.language import Language
from spacy.tokens import Doc
from spacy.util import filter_spans
from spacy_llm.registry import registry

LABELS = {"INCREASES": "The first concept makes the second one larger, more common or stronger.",
          "DECREASES": "The first concept makes the second one smaller, less common or weaker."}


@registry.llm_models("bloom_debater.BLOOM.v1")
def bloom_model(max_tokens: int = 120, temperature: float = 0.1):
    """spaCy-LLM model: prompts per doc shard in, BLOOM's answers out, via the LangChain BloomLLM."""
    from .lc import BloomLLM
    model = BloomLLM(max_tokens=max_tokens, temperature=temperature)

    def run(prompts: Iterable[Iterable[str]]) -> Iterable[Iterable[str]]:
        return [[model.invoke(p) for p in shard] for shard in prompts]

    return run


@Language.component("debate_concepts")
def debate_concepts(doc: Doc) -> Doc:
    from .graph import concept_key
    spans = [ch for ch in doc.noun_chunks if concept_key(ch)]
    spans += [e for e in doc.ents if e.label_ in ("ORG", "GPE", "NORP", "LAW", "EVENT") and concept_key(e)]
    doc.ents = [doc.char_span(s.start_char, s.end_char, label="CONCEPT") for s in filter_spans(spans)]
    return doc


@lru_cache(maxsize=1)
def pipeline():
    import spacy
    nlp = spacy.load("en_core_web_sm")
    nlp.add_pipe("debate_concepts")
    nlp.add_pipe("llm", config={
        "task": {"@llm_tasks": "spacy.REL.v1", "labels": ",".join(LABELS), "label_definitions": LABELS},
        "model": {"@llm_models": "bloom_debater.BLOOM.v1"},
    })
    return nlp


def relations(texts: list[str]):
    """(cause concept, effect concept, sign, text index) for each relation BLOOM states."""
    from .graph import concept_key
    out = []
    for i, doc in enumerate(pipeline().pipe(texts)):
        for r in getattr(doc._, "rel", []) or []:
            a, b = concept_key(doc.ents[r.dep]), concept_key(doc.ents[r.dest])
            if a and b and a != b and r.relation in LABELS:
                out.append((a, b, 1 if r.relation == "INCREASES" else -1, i))
    return out
