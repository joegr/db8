"""Scythe's round timer (scythe/frontend/src/lib/round.ts), kept in Redis.

As there, a clock is start times and banked milliseconds, never a ticking count, so nothing is lost if a page or the
server goes away, and every screen counts the same second. One thing runs at a time: the speech, or one side's prep.
Starting one banks the other.

What is added is who starts it. Nobody presses a button between speeches:

  - The moment a speech ends, the next speaker's prep runs. It runs until their first word, when the speech clock starts.
    So every gap is charged to whoever is making it, a person reading or a model thinking.
  - When a side has no prep left, its speech clock starts by itself.
  - In cross-examination there is no prep: one clock runs for the whole exchange.

Every change is one Lua script on Redis's own time, so two servers can't disagree. This file needs only a redis client
and a key prefix; nothing here knows about the rest of the arena.
"""
import json

LUA = """
local key, due, id = KEYS[1], KEYS[2], ARGV[1]
local op, a = ARGV[2], cjson.decode(ARGV[3])
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
local raw = redis.call('GET', key)
local c = raw and cjson.decode(raw)

local function bank(at)
  if not c.running then return end
  local ms = math.max(0, at - c.running.since)
  if c.running.what == 'speech' then c.used = c.used + ms else c.prep[c.running.what] = c.prep[c.running.what] + ms end
  c.running = nil
end
local function run(what, at)
  bank(at)
  c.running = {what = what, since = at}
end
-- The next speaker's time starts now: their prep, or the speech itself if they have none left or it is an exchange.
local function up(at)
  if c.exchange or c.prep[c.side] >= c.prep_ms then run('speech', at) else run(c.side, at) end
end

if op == 'open' then
  if c then return raw end
  c = {prep_ms = a.prep_ms, prep = a.prep, used = a.used, version = 0}
end
if not c then return false end

if op == 'open' or op == 'next' then
  if op == 'next' then
    if a.turn <= c.turn then return cjson.encode(c) end       -- done already
    bank(now)
    c.held = nil
    if a.block ~= c.block then c.used = 0 end
  end
  c.turn, c.block, c.side, c.exchange, c.speech_ms = a.turn, a.block, a.side, a.exchange, a.speech_ms
  up(now)
elseif op == 'begin' then
  if a.turn ~= c.turn or not c.running or c.running.what == 'speech' then return raw end
  run('speech', now)
elseif op == 'tick' then
  -- Prep that ran out became speech at the moment it did, however late this is noticed.
  if c.running and c.running.what ~= 'speech' then
    local out = c.running.since + c.prep_ms - c.prep[c.running.what]
    if now < out then return raw end
    run('speech', out)
  else return raw end
elseif op == 'stop' then
  bank(now)
  c.held = nil
elseif op == 'hold' then
  if not c.running then return raw end
  local what = c.running.what
  bank(now)
  c.held = what
elseif op == 'go' then
  if not c.held then return raw end
  run(c.held, now)
  c.held = nil
elseif op == 'shift' then                                      -- time nobody could have used
  if c.running then c.running.since = math.min(now, c.running.since + a.ms) end
end

c.version = c.version + 1
if c.running then
  local left = c.running.what == 'speech' and c.speech_ms - c.used or c.prep_ms - c.prep[c.running.what]
  redis.call('ZADD', due, c.running.since + left, id)
else redis.call('ZREM', due, id) end
local out = cjson.encode(c)
redis.call('SET', key, out)
return out
"""


class Clock:
    def __init__(self, redis, prefix: str = "arena:"):
        self.r, self.prefix, self.due = redis, prefix, f"{prefix}due"
        self.script = redis.register_script(LUA)

    def _do(self, n: str, op: str, **a) -> dict | None:
        got = self.script(keys=[f"{self.prefix}clock:{n}", self.due], args=[n, op, json.dumps(a)])
        return json.loads(got) if got else None

    def now(self) -> int:
        s, us = self.r.time()
        return s * 1000 + us // 1000

    def get(self, n: str) -> dict | None:
        got = self.r.get(f"{self.prefix}clock:{n}")
        return json.loads(got) if got else None

    def open(self, n: str, turn: dict, prep_ms: int, prep: dict | None = None, used: int = 0) -> dict:
        """Start a round's clock on a turn: {turn, block, side, exchange, speech_ms}. `prep` and `used` are what was
        spent already, when a round is picked up again."""
        return self._do(n, "open", **turn, prep_ms=prep_ms, prep=prep or {"pro": 0, "con": 0}, used=used)

    def begin(self, n: str, turn: int) -> dict | None:
        """The first word: prep stops and the speech clock starts."""
        return self._do(n, "begin", turn=turn)

    def next(self, n: str, turn: dict) -> dict | None:
        """The speech is given. The next speaker's time starts at once."""
        return self._do(n, "next", **turn)

    def tick(self, n: str) -> dict | None:
        return self._do(n, "tick")

    def stop(self, n: str) -> dict | None:
        return self._do(n, "stop")

    def hold(self, n: str) -> dict | None:
        """Pause the round: nobody's time runs, and it can't run out, until go()."""
        return self._do(n, "hold")

    def go(self, n: str) -> dict | None:
        """Carry on with whatever was running when it was held."""
        return self._do(n, "go")

    def shift(self, n: str, ms: int) -> dict | None:
        """Give back time the server itself lost."""
        return self._do(n, "shift", ms=ms)

    def drop(self, n: str) -> None:
        self.r.delete(f"{self.prefix}clock:{n}")
        self.r.zrem(self.due, n)

    def ripe(self) -> list[str]:
        """The rounds whose running time is up."""
        return [x.decode() if isinstance(x, bytes) else x for x in self.r.zrangebyscore(self.due, 0, self.now())]


def spent(c: dict, now: int) -> dict:
    """What has been used up to `now`, in milliseconds: {"speech", "pro", "con"}."""
    out = {"speech": c["used"], **c["prep"]}
    if c.get("running"):
        out[c["running"]["what"]] += max(0, now - c["running"]["since"])
    return out


def speech_left(c: dict, now: int) -> int:
    return c["speech_ms"] - spent(c, now)["speech"]
