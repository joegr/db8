"""Hosted models: the ones the server's operator lists in DEBATE_MODELS (and DEBATE_JUDGE_MODELS), by name.

An entry is "name=spec" or just "spec", where spec is anything debate_harness.models.resolve takes from the command
line: a LangChain provider:model, or an OpenAI-compatible https://host/v1?key=ENV_VAR#model. A page sees and sends only
the names. The specs, and the keys they name, stay on the server.

Settings follow the spec, each after a semicolon:

  mini=openai:gpt-5.4-mini;in=0.75;cached=0.075;out=4.50;reasoning=off

  in, cached, out   its price in dollars per million tokens: read, read from the provider's cache, and written. PRICES
                    has a few models'; any other without one is charged UNKNOWN here, on purpose dear, so that the
                    spending limits (ledger.py) hold.
  reasoning         off (the default), or how hard it may think (low, medium, high…). Hidden reasoning is paid for like
                    speech and heard by nobody, so it is switched off wherever this knows how; `auto` leaves it alone.
  anything else     a setting of the model's LangChain client, by name: max_tokens=900, temperature=0.7
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from django.conf import settings

log = logging.getLogger("arena.hosted")

NAMED = re.compile(r"^([\w.:-]+)=(.+)$")      # a name can't hold "/", "?" or ";", so a URL's ?key=VAR is never taken for one
# Dollars per million tokens (read, read from cache, written), from the providers' price pages on 2026-12-21.
PRICES = {"gpt-5.4-nano": (0.20, 0.02, 1.25), "gpt-5.4-mini": (0.75, 0.075, 4.50), "claude-haiku-5-5": (0.10, 0.01, 0.50),
          "deepseek-flash": (0.30, 0.006, 1.20)}
UNKNOWN = (5.0, 5.0, 25.0)
_warned: set[str] = set()


@dataclass
class Entry:
    name: str
    spec: str
    options: dict[str, str] = field(default_factory=dict)

    @property
    def model(self) -> str:
        return urlsplit(self.spec).fragment if "://" in self.spec else self.spec.split(":", 1)[-1]


def entries(listed: list[str]) -> dict[str, Entry]:
    out = {}
    for entry in listed:
        entry, *options = [x.strip() for x in entry.split(";")]
        m = NAMED.match(entry)
        name, spec = (m.group(1), m.group(2).strip()) if m else (entry, entry)
        if name.startswith(("http:", "https:")):
            raise ValueError(f"give the model at {spec.split('?')[0]} a name: name={spec.split('?')[0]}…")
        given = {}
        for o in filter(None, options):
            k, eq, v = o.partition("=")
            if not eq:
                raise ValueError(f"{name}'s setting {o!r} should look like setting=value")
            given[k.strip()] = v.strip()
        out[name] = Entry(name, spec, given)
    return out


def parse(listed: list[str]) -> dict[str, str]:
    """Each model's spec, by its name."""
    return {name: e.spec for name, e in entries(listed).items()}


def debaters() -> dict[str, str]:
    return parse(settings.MODELS)


def judges() -> dict[str, str]:
    return parse(settings.JUDGE_MODELS)


def _entry(name: str, judge: bool) -> Entry | None:
    return entries(settings.JUDGE_MODELS if judge else settings.MODELS).get(name)


def price(name: str, judge: bool = False) -> tuple[float, float, float]:
    """What a model costs, in dollars per million tokens read, read from cache, and written: nothing for a person, or
    a model that isn't a hosted one (Ollama's, a canned one)."""
    e = _entry(name, judge)
    if e is None:
        return 0.0, 0.0, 0.0
    known = PRICES.get(e.model)
    if known is None and not {"in", "out"} <= e.options.keys():
        if name not in _warned:
            _warned.add(name)
            log.warning("no price is known for %s, so it is charged at $%g and $%g per million tokens: give it in= and out= (arena/hosted.py)",
                        name, UNKNOWN[0], UNKNOWN[2])
        known = UNKNOWN
    base = known or (0.0, None, 0.0)
    read = float(e.options.get("in", base[0]))
    # A price of its own for reading, but none for the cache: count no discount that wasn't stated.
    cached = float(e.options["cached"]) if "cached" in e.options else read if "in" in e.options or base[1] is None else base[1]
    return read, cached, float(e.options.get("out", base[2]))


def _value(v: str) -> Any:
    try:
        return json.loads(v)
    except ValueError:
        return v


def _reasoning(e: Entry, fields: dict) -> dict:
    """What switches a model's hidden reasoning off, or sets how hard it thinks."""
    want = e.options.get("reasoning", "off")
    if want == "auto":
        return {}
    off = want in ("off", "none")
    host = urlsplit(e.spec).hostname or "" if "://" in e.spec else ""
    if off and (host == "api.deepseek.com" or host.endswith(".deepseek.com")):
        return {"extra_body": {"thinking": {"type": "disabled"}}}
    if "reasoning_effort" in fields:
        if not off:
            return {"reasoning_effort": want}
        if (m := re.match(r"gpt-5(\.\d+)?(-|$)", e.model)):     # the first GPT-5s can't switch it off, only down
            return {"reasoning_effort": "none" if m.group(1) else "minimal"}
        if "reasoning" in e.options:                            # asked for by name: this server takes the setting
            return {"reasoning_effort": "none"}
        return {}
    if "reasoning" in e.options:
        raise ValueError(f"{e.name}: how to set reasoning for {e.spec.split('?')[0]} isn't known here. Give the client's own setting instead")
    return {}


def model(name: str, judge: bool = False, round_id: str | None = None):
    """A new client for a hosted model: capped at DEBATE_MAX_TOKENS a turn, reporting its token counts, its reasoning
    off, and any settings its entry gives. `round_id` keeps a round's calls to OpenAI on the machines that hold its
    prompt in their cache."""
    from debate_harness.models import resolve
    e = _entry(name, judge)
    m = resolve(e.spec)
    fields = getattr(type(m), "model_fields", {})
    update = {k: v for k, v in (("max_tokens", settings.MAX_TOKENS), ("max_output_tokens", settings.MAX_TOKENS),
                                ("stream_usage", True)) if k in fields}
    update.update(_reasoning(e, fields))
    if round_id and "model_kwargs" in fields and e.spec.startswith("openai:"):
        # A digest: the id holds the motion's words, and the key needs only to be the round's own.
        update["model_kwargs"] = {**(m.model_kwargs or {}), "prompt_cache_key": hashlib.sha256(round_id.encode()).hexdigest()[:32]}
    for k, v in e.options.items():
        if k in ("in", "cached", "out", "reasoning"):
            continue
        if k not in fields:
            raise ValueError(f"{name}: its client has no setting {k!r}")
        update[k] = _value(v)
    return m.model_copy(update=update) if update else m
