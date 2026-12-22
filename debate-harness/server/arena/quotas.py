"""What one person may use, with accounts on (DEBATE_ACCOUNTS=1): rounds a day, rounds at once, and in each round,
the models' tokens, the voice's characters and the minutes of their own speech written down. Each costs money at the
providers, so each has a limit, and so do the dollars they come to (ledger.py). Without accounts the server is one person's, and nothing here applies.

Daily counts live in Django's cache (Redis when servers share the work), by UTC day. The limits on a round are kept
by the round itself (live.Round), and what it used is saved with it (Round.usage).
"""
import datetime as dt

from django.conf import settings
from django.core.cache import cache
from ninja.errors import HttpError

from accounts.limits import Throttled, words


def per_day(user) -> int:
    return user.rounds_per_day if user.rounds_per_day is not None else settings.ROUNDS_PER_DAY


def _today(user) -> str:
    return f"debate:quota:rounds:{user.pk}:{dt.datetime.now(dt.UTC).date().isoformat()}"


def rounds_today(user) -> int:
    return cache.get(_today(user)) or 0


def until_tomorrow() -> int:
    now = dt.datetime.now(dt.UTC)
    return int((dt.datetime.combine(now.date() + dt.timedelta(days=1), dt.time(), dt.UTC) - now).total_seconds()) + 1


def live_count(user, besides: str | None = None) -> int:
    """This person's rounds that are queued or running (not counting one)."""
    if settings.RUN_ROUNDS == "workers":
        from . import bus
        return sum(1 for id in bus.owned(user.pk) if id != besides)
    from . import live
    return sum(1 for r in list(live._rounds.values()) if r.owner == user.pk and not r.finished and r.id != besides)


def one_at_a_time(user, resuming: str | None = None) -> None:
    """Refuse another round while this person has as many going as they may (one that is `resuming` is no other)."""
    if user is None or live_count(user, resuming) < settings.LIVE_PER_PERSON:
        return
    raise HttpError(409, "You already have a round going. Finish or stop it first." if settings.LIVE_PER_PERSON == 1 else
                    f"You already have {settings.LIVE_PER_PERSON} rounds going. Finish or stop one first.")


def start(user) -> None:
    """Count one round started by `user`, or refuse it: one at a time (DEBATE_LIVE_PER_PERSON), so many a day
    (DEBATE_ROUNDS_PER_DAY, or theirs). give_back() if the round then doesn't start after all."""
    if not settings.ACCOUNTS or user is None:
        return
    one_at_a_time(user)
    key, most = _today(user), per_day(user)
    cache.add(key, 0, 2 * 24 * 3600)
    try:
        n = cache.incr(key)
    except ValueError:                          # expired between add and incr
        cache.set(key, 1, 2 * 24 * 3600)
        n = 1
    if n > most:
        cache.decr(key)
        wait = until_tomorrow()
        raise Throttled(wait, f"You've started your {most} rounds for today. You can start more in {words(wait)}." if most else
                        "Your account can't start rounds.")


def give_back(user) -> None:
    if settings.ACCOUNTS and user is not None:
        try:
            cache.decr(_today(user))
        except ValueError:
            pass
