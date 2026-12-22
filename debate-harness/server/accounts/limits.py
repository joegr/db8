"""Rate limits, as Scythe's: how often one person (or, signed out, one address) may call the API.

Every signed-in request counts toward a general budget, and writes toward a smaller one; a round's microphone, sent
in quarter-second pieces, has a budget of its own; and starting rounds, signing in and signing up have their own.
A refused call answers 429 with Retry-After, in plain words.

The counts live in Django's cache: Redis when servers share the work, this process's memory otherwise.
DEBATE_THROTTLE=0 turns every limit off (tests of the page only).
"""
import time

from django.conf import settings
from django.core.cache import cache
from ninja.errors import HttpError

TOO_MANY = "Too many requests. Wait {wait} and try again."

# (calls, seconds) per person. Generous: they stop a runaway script or a stolen token, not a busy debater.
EVERYTHING = (1200, 300)
WRITES = (300, 300)
BUCKETS = {
    "mic": (1500, 300),         # four pieces a second, for five minutes on end, and some
    "start": (20, 600),         # starting rounds (the day's quota is quotas.py's)
}


class Throttled(HttpError):
    def __init__(self, retry_after: int, message: str | None = None):
        super().__init__(429, message or TOO_MANY.format(wait=words(retry_after)))
        self.retry_after = retry_after


def words(seconds: int) -> str:
    if seconds < 60:
        return "a few seconds" if seconds < 10 else f"{seconds} seconds"
    minutes = -(-seconds // 60)
    if minutes < 90:
        return "a minute" if minutes == 1 else f"{minutes} minutes"
    hours = round(minutes / 60)
    return "an hour" if hours == 1 else f"{hours} hours"


def client_address(request) -> str:
    """The caller's address: the header the platform's edge writes (DEBATE_CLIENT_IP_HEADER, Fly-Client-IP on Fly),
    if this server is behind one; else the socket's peer. Never a header nothing vouches for, such as
    X-Forwarded-For or a Fly-Client-IP that reached a server not on Fly: a caller may write those."""
    from django.conf import settings
    return (settings.CLIENT_IP_HEADER and request.META.get(settings.CLIENT_IP_HEADER)) or request.META.get("REMOTE_ADDR", "")


def who(request) -> str:
    user = getattr(request, "user", None)
    if user is not None and getattr(user, "is_authenticated", False):
        return f"u{user.pk}"
    return f"ip{client_address(request)}"


def hit(key: str, limit: int, window: int) -> None:
    """Count one call against `key`: at most `limit` in a fixed window of `window` seconds, else Throttled."""
    if not settings.THROTTLE:
        return
    k = f"debate:rate:{key}"
    now = time.time()
    cache.add(f"{k}:t", now, window)  # when this window started
    if cache.add(k, 1, window):
        return
    try:
        n = cache.incr(k)
    except ValueError:  # the window ended between add and incr
        cache.set(k, 1, window)
        cache.set(f"{k}:t", now, window)
        return
    if n > limit:
        started = cache.get(f"{k}:t") or now
        raise Throttled(max(1, int(window - (now - started)) + 1))


def over(key: str, limit: int, window: int) -> None:
    """Throttled if `key` has already been counted `limit` times in its window. Checks without counting, for limits
    that only count failures."""
    if not settings.THROTTLE:
        return
    k = f"debate:rate:{key}"
    if (cache.get(k) or 0) >= limit:
        started = cache.get(f"{k}:t") or time.time()
        raise Throttled(max(1, int(window - (time.time() - started)) + 1))


def limit(request, bucket: str) -> None:
    """One call in `bucket` (see BUCKETS) for whoever is calling."""
    calls, window = BUCKETS[bucket]
    hit(f"{bucket}:{who(request)}", calls, window)


def member_request(request) -> None:
    """Every signed-in API call: the general budget, and the write budget for anything but a read. A round's
    microphone counts only toward its own."""
    w = who(request)
    if request.method == "POST" and request.path.endswith("/mic"):
        return limit(request, "mic")
    hit(f"all:{w}", *EVERYTHING)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        hit(f"writes:{w}", *WRITES)
