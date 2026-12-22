"""What rounds spend, in dollars: every model call, the voice's characters and the seconds the ears were sent.

Each round keeps its own ledger, by what was bought; it is saved with the round (its usage). With a database, every
purchase is also a row (models.Spend) that is only ever added to: the record to hold against a provider's bill
(manage.py debate_spend). Limits, in dollars (0: none):

  DEBATE_USD_PER_ROUND      a round that reaches it ends there
  DEBATE_USD_PER_DAY_EACH   what one person's rounds may spend in a day, with accounts
  DEBATE_USD_PER_DAY        what the whole server may spend in a day

A round that meets a day's limit pauses, to be resumed another day; and none starts past one. Limits are looked at
between turns, so each round under way may pass one by the turn it is in. The day is UTC's. Its running totals are kept
in Django's cache (Redis, when servers share the work), and made again from the rows if the cache loses them.

This is the server's own reckoning: the counts each provider sends back with its answers, at list prices. It reads no
bill and needs no access to a cloud account, so it knows nothing of free allowances, discounts, or what the servers
themselves cost. Hold it against the provider's own usage page now and then.

Prices: hosted.price() for models, DEBATE_TTS_PRICE and DEBATE_STT_PRICE for speech. What runs on this computer is free.
"""
from __future__ import annotations

import datetime as dt
import logging
import threading

from django.conf import settings
from django.core.cache import cache

from debate_site.db import given_back

log = logging.getLogger("arena.ledger")

KEEP = 2 * 24 * 3600                    # seconds a day's running total is kept
COUNTS = ("calls", "input", "cached", "output", "chars", "seconds")


def today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def model_usd(price: tuple[float, float, float], used: dict) -> float:
    cached = min(used["cached"], used["input"])
    return ((used["input"] - cached) * price[0] + cached * price[1] + used["output"] * price[2]) / 1e6


def _db() -> bool:
    return settings.STORE == "db"


def _key(day: dt.date, owner: int | None = None) -> str:
    return f"debate:spend:{day.isoformat()}" + (f":{owner}" if owner is not None else "")


def _summed(day: dt.date, owner: int | None) -> int:
    if not _db():
        return 0
    from django.db.models import Sum
    from .models import Spend
    q = Spend.objects.filter(day=day)
    if owner is not None:
        q = q.filter(owner_id=owner)
    return q.aggregate(x=Sum("micros"))["x"] or 0


@given_back
def spent(owner: int | None = None) -> float:
    """Dollars spent today: by one person's rounds, or by everyone's."""
    day = today()
    n = cache.get(_key(day, owner))
    if n is None:
        n = _summed(day, owner)
        cache.add(_key(day, owner), n, KEEP)
    return n / 1e6


def _count(day: dt.date, owner: int | None, micros: int):
    for who in {None, owner}:
        k = _key(day, who)
        try:
            cache.incr(k, micros)
        except ValueError:                      # nothing counted today, or the cache lost it: the rows know
            cache.set(k, max(_summed(day, who), micros), KEEP)


def day_over(owner: int | None = None) -> str | None:
    """Why nothing more may be spent today, in words; None if it may."""
    if settings.USD_PER_DAY and spent() >= settings.USD_PER_DAY:
        return "This server has spent what it may in a day. Rounds can go on tomorrow (from midnight UTC)."
    if settings.USD_PER_DAY_EACH and owner is not None and spent(owner) >= settings.USD_PER_DAY_EACH:
        return "You've used what one person may in a day. You can go on tomorrow (from midnight UTC)."
    return None


@given_back
def recorded(round_id: str) -> list:
    """A round's purchases, in order (with a database)."""
    from .models import Spend
    return list(Spend.objects.filter(round=round_id).order_by("id")) if _db() else []


class Ledger:
    """One round's spending. Safe to add to from any of its threads."""

    def __init__(self, round_id: str, owner: int | None = None, prices: dict[str, tuple[str, tuple]] | None = None):
        """`prices`: each seat's model, by name, and its price (hosted.price)."""
        self.id, self.owner, self.prices = round_id, owner, prices or {}
        self.voice_price = settings.TTS_PRICE / 1e6         # a character
        self.ear_price = settings.STT_PRICE / 60            # a second
        self.lines: dict[str, dict] = {}                    # "model gpt-5.4-nano" -> its counts, and dollars
        self.unwritten: dict[str, dict] = {}                # speech since the last flush(): a row a sentence would be many
        self.lock = threading.Lock()

    @property
    def usd(self) -> float:
        with self.lock:
            return sum(x["usd"] for x in self.lines.values())

    @property
    def tokens(self) -> int:
        with self.lock:
            return sum(x["input"] + x["output"] for x in self.lines.values())

    def summary(self) -> dict:
        with self.lock:
            return {k: {**{c: v[c] for c in COUNTS if v[c]}, "usd": round(v["usd"], 6), "estimated": v["estimated"]}
                    for k, v in self.lines.items()}

    def restore(self, lines: dict | None):
        """A resumed round's spending so far: from the rows, which also have the turn that was cut off, else from what
        was saved with its last finished turn."""
        rows = recorded(self.id)
        with self.lock:
            self.lines = {}
            for r in rows:
                self._into(self.lines, f"{r.kind} {r.model}".strip(), {c: getattr(r, c) for c in COUNTS}, r.micros / 1e6, r.estimated)
            for k, v in (lines or {}).items():
                if rows and v["usd"]:               # the rows have it; they leave out only what was free
                    continue
                self._into(self.lines, k, v, v["usd"], v.get("estimated", 0))

    @staticmethod
    def _into(lines: dict, what: str, counts: dict, usd: float, estimated: int):
        x = lines.setdefault(what, {**dict.fromkeys(COUNTS, 0), "usd": 0.0, "estimated": 0})
        for c in COUNTS:
            x[c] += counts.get(c) or 0
        x["usd"] += usd
        x["estimated"] += estimated

    # ---------------------------------------------------------------- buying
    def model(self, seat: str, used: dict):
        """One model call (Debate's on_usage)."""
        name, price = self.prices.get(seat, (seat, (0.0, 0.0, 0.0)))
        counts = {"calls": 1, "input": used["input"], "cached": used["cached"], "output": used["output"]}
        usd, estimated = model_usd(price, used), int(bool(used["estimated"]))
        with self.lock:
            self._into(self.lines, f"model {name}", counts, usd, estimated)
        self._write([(f"model {name}", {**counts, "usd": usd, "estimated": estimated})])

    def voice(self, chars: int):
        self._speech("voice", {"calls": 1, "chars": chars}, chars * self.voice_price)

    def ears(self, seconds: float, calls: int = 1):
        self._speech("ears", {"calls": calls, "seconds": seconds}, seconds * self.ear_price)

    def _speech(self, what: str, counts: dict, usd: float):
        with self.lock:
            self._into(self.lines, what, counts, usd, 0)
            self._into(self.unwritten, what, counts, usd, 0)

    def flush(self):
        """Record the speech bought since last time: after each turn, and when the round ends or stops here."""
        with self.lock:
            now, self.unwritten = self.unwritten, {}
        self._write(list(now.items()))

    def _write(self, bought: list[tuple[str, dict]]):
        """Keep a record, and count it toward the day. Never fatal: a round doesn't end because its bill couldn't be
        written down, but the log says so."""
        bought = [(what, x) for what, x in bought if x["usd"] > 0]      # what's free isn't on any bill
        if not bought:
            return
        try:
            self._record(bought)
        except Exception:
            log.exception("round %s: couldn't record what it spent: %s", self.id, bought)

    @given_back
    def _record(self, bought: list[tuple[str, dict]]):
        day = today()
        rows = []
        for what, x in bought:
            kind, _, name = what.partition(" ")
            rows.append({"round": self.id, "owner_id": self.owner, "day": day, "kind": kind, "model": name,
                         "micros": max(1, round(x["usd"] * 1e6)), "estimated": x.get("estimated") or 0,
                         **{c: x.get(c) or 0 for c in COUNTS}})
        if _db():
            from .models import Spend
            Spend.objects.bulk_create([Spend(**r) for r in rows])
        _count(day, self.owner, sum(r["micros"] for r in rows))

    # ---------------------------------------------------------------- limits
    def round_over(self) -> str | None:
        """Why this round may spend no more, in words; None if it may."""
        if settings.USD_PER_ROUND and self.usd >= settings.USD_PER_ROUND:
            return f"the round reached its limit of ${settings.USD_PER_ROUND:,.2f}"
        return None

    @property
    def paid(self) -> bool:
        """Whether anything in this round costs money."""
        return any(any(p) for _, p in self.prices.values())
