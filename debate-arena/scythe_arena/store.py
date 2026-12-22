"""Storage: the public chain and the private records, in one SQLite file.

  blocks    the chain. Public. Each block seals the transactions of one write, names the block before it and is signed by
            the server. What a private event leaves on it is {"type": "commit", "digest"}: a hash over salted, signed
            content that says nothing about the debate, not even which debate, or that two commits belong together.
  events    the private records: each event encrypted under its debate's own key
  logs      one row per debate or tournament, with its wrapped key; members, who may read it
  cards     the library. Public cards are committed to the chain by digest.

An event and the block that commits it are written in one transaction, so neither can exist without the other.
"""
import hashlib
import json
import pickle
import secrets
import sqlite3
import threading
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import cards as C
from . import rules
from .crypto import ZERO, Keys, Tampered, digest, merkle_path, merkle_root, seal, sign, unseal, verify

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts(handle TEXT PRIMARY KEY, key TEXT UNIQUE NOT NULL, created TEXT NOT NULL, admin INTEGER NOT NULL DEFAULT 0, salt TEXT, height INTEGER);
CREATE TABLE IF NOT EXISTS topics(id TEXT PRIMARY KEY, motion TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS cards(id INTEGER PRIMARY KEY, digest TEXT NOT NULL, topic TEXT NOT NULL REFERENCES topics(id), side TEXT NOT NULL,
  record TEXT NOT NULL, owner TEXT, status TEXT NOT NULL CHECK(status IN ('private','pending','public')));
CREATE INDEX IF NOT EXISTS cards_topic ON cards(topic, status);
CREATE UNIQUE INDEX IF NOT EXISTS cards_public ON cards(digest) WHERE status = 'public';
CREATE TABLE IF NOT EXISTS logs(id TEXT PRIMARY KEY, kind TEXT NOT NULL, wrapped BLOB NOT NULL, codes BLOB, tournament TEXT, active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS members(log TEXT NOT NULL REFERENCES logs(id), handle TEXT NOT NULL, PRIMARY KEY(log, handle));
CREATE INDEX IF NOT EXISTS members_handle ON members(handle);
CREATE INDEX IF NOT EXISTS logs_tournament ON logs(tournament);
CREATE TABLE IF NOT EXISTS codes(hash TEXT PRIMARY KEY, log TEXT NOT NULL REFERENCES logs(id), role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(log TEXT NOT NULL REFERENCES logs(id), seq INTEGER NOT NULL, blob BLOB NOT NULL, height INTEGER NOT NULL, PRIMARY KEY(log, seq));
CREATE TABLE IF NOT EXISTS blocks(height INTEGER PRIMARY KEY, hash TEXT NOT NULL, header TEXT NOT NULL, sig TEXT NOT NULL, txs TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS confirms(log TEXT NOT NULL REFERENCES logs(id), handle TEXT NOT NULL, key TEXT NOT NULL, sig TEXT NOT NULL, PRIMARY KEY(log, handle));
CREATE TABLE IF NOT EXISTS usage(card INTEGER NOT NULL, log TEXT NOT NULL, handle TEXT NOT NULL, won INTEGER NOT NULL, PRIMARY KEY(card, log, handle));
CREATE TRIGGER IF NOT EXISTS blocks_keep BEFORE UPDATE ON blocks BEGIN SELECT RAISE(ABORT, 'the chain is append-only'); END;
CREATE TRIGGER IF NOT EXISTS blocks_stay BEFORE DELETE ON blocks BEGIN SELECT RAISE(ABORT, 'the chain is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_keep BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT, 'records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_stay BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT, 'records are append-only'); END;
"""

CODE = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"        # game-state's: no I, O, 0 or 1
KEEP = 1000         # records held in memory once checked
SHOW_USE_AT = 5     # rounds before a card's use is shown, so the library doesn't give away what was read in any one debate


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_code() -> str:
    return "-".join("".join(secrets.choice(CODE) for _ in range(4)) for _ in range(3))      # 60 bits


def code_hash(code: str) -> str:
    return digest("code", "".join(ch for ch in code.upper() if ch.isalnum()))


def slug(motion: str) -> str:
    return "-".join("".join(ch if ch.isascii() and ch.isalnum() else " " for ch in motion.lower()).split())[:80]


class Store:
    def __init__(self, folder: Path):
        self.keys = Keys(folder / "keys")
        self.lock = threading.RLock()
        self.checked = OrderedDict()            # record: (the stored bytes it was read from, its events, its state)
        self.db = sqlite3.connect(folder / "arena.db", check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        if "salt" not in {r["name"] for r in self.all("PRAGMA table_info(accounts)")}:        # made before sign-ups were sealed
            self.db.executescript("ALTER TABLE accounts ADD COLUMN salt TEXT; ALTER TABLE accounts ADD COLUMN height INTEGER;")
        with self.write():
            if not self.one("SELECT 1 FROM blocks"):
                self._append([{"type": "genesis", "name": "Scythe Arena", "authority": self.keys.public}])

    def all(self, sql, *args):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def one(self, sql, *args):
        with self.lock:
            return self.db.execute(sql, args).fetchone()

    @contextmanager
    def write(self):
        """One transaction. Nested uses join the outer one."""
        with self.lock:
            if self.db.in_transaction:
                yield
                return
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------ the chain

    def head(self) -> dict:
        r = self.one("SELECT height, hash FROM blocks ORDER BY height DESC LIMIT 1")
        return dict(r) if r else {"height": -1, "hash": ZERO}

    def _append(self, txs: list[dict], at: str | None = None) -> int:
        head = self.head()
        header = {"height": head["height"] + 1, "prev": head["hash"], "root": merkle_root(txs), "count": len(txs), "time": at or now()}
        self.db.execute("INSERT INTO blocks VALUES(?,?,?,?,?)", (header["height"], digest("block", header), json.dumps(header),
                        sign(self.keys.authority, "block", header), json.dumps(txs, ensure_ascii=False)))
        return header["height"]

    @staticmethod
    def _block(r) -> dict:
        return {"header": json.loads(r["header"]), "hash": r["hash"], "sig": r["sig"], "txs": json.loads(r["txs"])}

    def blocks(self, start: int, count: int) -> list[dict]:
        return [self._block(r) for r in self.all("SELECT * FROM blocks WHERE height >= ? ORDER BY height LIMIT ?", start, count)]

    def headers(self, start: int, count: int) -> list[dict]:
        return [{"header": json.loads(r["header"]), "hash": r["hash"], "sig": r["sig"]}
                for r in self.all("SELECT header, hash, sig FROM blocks WHERE height >= ? ORDER BY height LIMIT ?", start, count)]

    def results(self) -> list[dict]:
        out = []
        for r in self.all("SELECT height, txs FROM blocks WHERE txs LIKE '%\"type\": \"result\"%' ORDER BY height"):
            out += [{**t, "height": r["height"]} for t in json.loads(r["txs"]) if t["type"] == "result"]
        return out

    # ------------------------------------------------------------ people

    def add_account(self, handle: str, key: str) -> dict:
        """Seal a name and its key on the chain, salted, so the chain names nobody. Returns the salt and the proof: whoever
        holds them can show which key the name was given, and when."""
        salt = secrets.token_hex(16)
        with self.write():
            height = self._append([{"type": "account", "digest": digest("account", {"handle": handle, "key": key, "salt": salt})}])
            self.db.execute("INSERT INTO accounts(handle, key, created, salt, height) VALUES(?,?,?,?,?)", (handle, key, now(), salt, height))
        return self._people([handle])[handle]

    def _people(self, handles) -> dict:
        out = {}
        for h in sorted(set(handles)):
            r = self.one("SELECT key, salt, height FROM accounts WHERE handle=?", h)
            if r and r["salt"]:
                out[h] = {"salt": r["salt"], "proof": self._proof(r["height"], digest("account", {"handle": h, "key": r["key"], "salt": r["salt"]}), "account")}
        return out

    def confirm(self, log: str, handle: str, ended: str, winner: str | None, sig: str) -> None:
        """A debater's device checked the finished record and signed for how it ended."""
        got, key = rules.ending(self.state(log)), self.one("SELECT key FROM accounts WHERE handle=?", handle)["key"]
        rules.need(got and handle in got["players"].values(), "there is no result to confirm")
        rules.need((ended, winner) == (got["ended"], got["winner"]) and rules.confirm_ok(self.keys.public, log, got, key, sig), "that isn't how it ended")
        with self.write():
            self.db.execute("INSERT OR IGNORE INTO confirms VALUES(?,?,?,?)", (log, handle, key, sig))

    def confirms(self, log: str) -> dict:
        return {r["handle"]: {"key": r["key"], "sig": r["sig"]} for r in self.all("SELECT * FROM confirms WHERE log=? ORDER BY handle", log)}

    # ------------------------------------------------------------ private records

    def _key(self, log: str) -> bytes:
        return self.keys.open_log_key(log, self.one("SELECT wrapped FROM logs WHERE id=?", log)["wrapped"])

    def events(self, log: str) -> list[dict]:
        key = self._key(log)
        return [unseal(key, r["blob"], f"event/{log}/{r['seq']}") for r in self.all("SELECT seq, blob FROM events WHERE log=? ORDER BY seq", log)]

    def _stored(self, log: str) -> str:
        """A hash of everything a record is read from: its sealed events, its key, and its entries on the chain. For a
        tournament, also how each finished match began and ended, which its results must agree with."""
        h = hashlib.sha256()
        with self.lock:
            r = self.one("SELECT kind, wrapped FROM logs WHERE id=?", log)
            rows = self.all("SELECT e.seq, e.blob, b.txs FROM events e JOIN blocks b ON b.height=e.height WHERE e.log=? ORDER BY e.seq", log)
            if r["kind"] == "tournament":
                rows += self.all("""SELECT l.id, l.wrapped, e.seq, e.blob, b.txs FROM logs l JOIN events e ON e.log=l.id AND (e.seq=0 OR e.seq=(SELECT max(seq) FROM events WHERE log=l.id))
                                    JOIN blocks b ON b.height=e.height WHERE l.tournament=? AND l.active=0 ORDER BY l.id, e.seq""", log)
        for part in (r["kind"], r["wrapped"], *(x for row in rows for x in row)):
            part = part if isinstance(part, bytes) else str(part).encode()
            h.update(len(part).to_bytes(8, "big") + part)
        return h.hexdigest()

    def _keep(self, log: str, stored: str, events: list[dict], st: dict) -> None:
        with self.lock:
            self.checked[log] = (stored, pickle.dumps(events), pickle.dumps(st))
            self.checked.move_to_end(log)
            if len(self.checked) > KEEP:
                self.checked.popitem(last=False)

    def state(self, log: str) -> dict:
        """A record's derived state. A record that was tampered with is `invalid`, not an error. A record already checked
        isn't checked again until a stored byte of it changes, so altering one still shows at once. One caller checks it
        while the rest wait for what it finds: a whole tournament asks at the moment a match ends."""
        with self.lock:
            stored, had = self._stored(log), self.checked.get(log)
            return pickle.loads(had[2]) if had and had[0] == stored else self._check(log, stored)

    def _check(self, log: str, stored: str) -> dict:
        kind = self.one("SELECT kind FROM logs WHERE id=?", log)["kind"]
        replay = rules.debate if kind == "debate" else rules.tournament
        try:
            events = self.events(log)
        except Tampered as x:
            return {**replay([]), "error": str(x)}
        if wrong := rules.chain_errors(log, events, self.keys.public):
            return {**replay([]), "error": wrong}
        if wrong := self._not_theirs(events):
            return {**replay([]), "error": wrong}
        committed = {r["seq"]: r["txs"] for r in self.all("SELECT e.seq, b.txs FROM events e JOIN blocks b ON b.height=e.height WHERE e.log=?", log)}
        for n, e in enumerate(events):
            if rules.event_digest(e) not in committed.get(n, ""):
                return {**replay([]), "error": f"event {n} isn't the one on the chain"}
        st = {**replay(events), "seq": len(events), "head": rules.event_digest(events[-1]), "by": events[0]["core"]["by"]}
        for e in events if kind == "tournament" else []:
            if e["core"]["kind"] in rules.OUTCOMES and (wrong := rules.result_error(log, st, e["core"]["body"], self._verdict(e["core"]["body"]["debate"]))):
                return {**replay([]), "error": wrong}
        if st["stage"] != "invalid":
            self._keep(log, stored, events, st)
        return st

    def _not_theirs(self, events: list[dict]) -> str | None:
        """Whoever's event wasn't signed with their account's own key."""
        for by, key in {(e["core"]["by"], e["key"]) for e in events}:
            if by != rules.SERVER and not rules.is_computer(by) and not self.one("SELECT 1 FROM accounts WHERE handle=? AND key=?", by, key):
                return f"{by} didn't sign with their own key"
        return None

    def frozen(self, log: str) -> bool:
        """A match that can never be finished: its record was damaged, or the arena stopped it. One whose result is sealed
        isn't, whatever happened to its speeches since: a rematch can't undo a result."""
        r = self.one("SELECT 1 FROM logs WHERE id=?", log)
        return bool(r) and self.state(log)["stage"] in ("invalid", "void") and not self._verdict(log)

    def _verdict(self, log: str) -> dict | None:
        """How a match ended, from its first and last events alone. A speech altered later freezes the match, not its bracket."""
        rows = self.all("SELECT e.seq, e.blob, b.txs FROM events e JOIN blocks b ON b.height=e.height WHERE e.log=? ORDER BY e.seq", log)
        if not rows:
            return None
        try:
            first, last = (unseal(self._key(log), r["blob"], f"event/{log}/{r['seq']}") for r in (rows[0], rows[-1]))
        except Tampered:
            return None
        return rules.verdict(first, last) if rules.event_digest(first) in rows[0]["txs"] and rules.event_digest(last) in rows[-1]["txs"] else None

    def sealed(self, log: str, value) -> bytes:
        """Something private kept outside the record for a while (a speech being written), under the debate's key."""
        return seal(self._key(log), value, f"live/{log}")

    def unsealed(self, log: str, blob: bytes):
        return unseal(self._key(log), blob, f"live/{log}")

    def _kept_for_a_match(self, log: str) -> bool:
        """Whether a running tournament may need this id. Anyone in it can work out its matches' ids, and people choose the
        ids of the debates they create, so one could otherwise take a match's place before it opens."""
        return any(log in rules.match_ids(r["id"]) for r in self.all("SELECT id FROM logs WHERE kind='tournament' AND active=1"))

    def member(self, log: str, handle: str):
        return self.one("SELECT 1 FROM members WHERE log=? AND handle=?", log, handle)

    def add_event(self, core: dict, key: str, sig: str, *, kind: str | None = None, tournament: str | None = None, clock: dict | None = None) -> dict:
        """Check an event against its record, then store it encrypted and commit it to the chain. Returns the new state.
        `kind` is given for a new record's first event."""
        log, seq = core["log"], core["seq"]
        if not verify(key, "event", core, sig):
            raise rules.Broken("the signature doesn't match")
        with self.write():
            row = self.one("SELECT kind FROM logs WHERE id=?", log)
            if kind:
                rules.need(row is None, "that record exists")
                rules.need(tournament or not self._kept_for_a_match(log), "that id is kept for a tournament's match")
                lkey, wrapped = self.keys.new_log_key(log)
                self.db.execute("INSERT INTO logs(id, kind, wrapped, tournament) VALUES(?,?,?,?)", (log, kind, wrapped, tournament))
                events = []
            else:
                rules.need(row is not None, "there is no such record")
                kind, lkey = row["kind"], self._key(log)
                before = self.state(log)
                rules.need(before["stage"] != "invalid", f"this record is frozen: {before['error']}")
                if (seq, core["prev"]) != (before["seq"], before["head"]):
                    raise rules.Moved("the record moved on; look again")
                events = pickle.loads(self.checked[log][1])
            if core["by"] != rules.SERVER and not rules.is_computer(core["by"]):
                saw = core.get("seen") or {}
                rules.need(self.one("SELECT 1 FROM blocks WHERE height=? AND hash=?", saw.get("height"), saw.get("hash")), "your device hasn't seen this arena's chain")
            # Whole seconds, and never earlier than the event before.
            e = {"core": core, "at": max(now(), events[-1]["at"] if events else ""), "salt": secrets.token_hex(16), "key": key, "sig": sig, **({"clock": clock} if clock else {})}
            events.append(e)
            if wrong := rules.chain_errors(log, events, self.keys.public, trusted=len(events) - 1):
                raise rules.Broken(wrong)
            if wrong := self._not_theirs([e]):
                raise rules.Broken(wrong)
            st = (rules.debate if kind == "debate" else rules.tournament)(events)
            if st["stage"] == "invalid":
                raise rules.Broken(st["error"])
            if kind == "tournament" and core["kind"] in rules.OUTCOMES:
                d = core["body"]["debate"]
                got = self.one("SELECT 1 FROM logs WHERE id=? AND tournament=?", d, log) and self._verdict(d)
                rules.need(got, "that match hasn't been decided")
                if wrong := rules.result_error(log, st, core["body"], got):
                    raise rules.Broken(wrong)
            if kind == "tournament" and core["kind"] == "rematch":
                rules.need(self.frozen(core["body"]["debate"]), "only a match that can't be finished is debated again")
                m = next(m for r in st["rounds"] for m in r["matches"] if m["id"] == core["body"]["match"])
                rules.need(m["again"] <= rules.REMATCHES, f"a match can be debated again {rules.REMATCHES} times at most")
                self.db.execute("UPDATE logs SET active=0 WHERE id=?", (core["body"]["debate"],))
            by = core["by"]
            seats = list(st["players"].values()) if kind == "debate" and seq == 0 else []
            judge = [st["judge"]] if kind == "debate" and seq == 0 else []
            for who in {by, *seats, *judge}:
                if who not in (rules.SERVER, rules.OPEN) and not rules.is_computer(who):
                    self.db.execute("INSERT OR IGNORE INTO members VALUES(?,?)", (log, who))
            txs = [{"type": "commit", "digest": rules.event_digest(e)}]
            if kind == "debate" and st["stage"] == "complete":
                person = rules.against_computer(st)
                pkey = self.one("SELECT key FROM accounts WHERE handle=?", person)["key"] if person else ""
                if result := rules.public_result(log, st, pkey, e["at"]):
                    txs.append(result)
                self._count_use(log, st)
            height = self._append(txs, e["at"])
            self.db.execute("INSERT INTO events VALUES(?,?,?,?)", (log, seq, seal(lkey, e, f"event/{log}/{seq}"), height))
            if st["stage"] in ("complete", "void", "stopped"):
                self.db.execute("UPDATE logs SET active=0, codes=NULL WHERE id=?", (log,))
                self.db.execute("DELETE FROM codes WHERE log=?", (log,))
            st = {**st, "seq": len(events), "head": rules.event_digest(e), "by": events[0]["core"]["by"]}
            self._keep(log, self._stored(log), events, st)      # if this is rolled back, the stored bytes won't match it
            return {**st, "height": height}

    def server_event(self, log: str, action: str, body: dict, by: str = rules.SERVER, **new) -> dict:
        """An event by the server, or by a computer debater or judge it runs. Signed with the server's key."""
        with self.write():
            st = {"seq": 0, "head": ZERO} if "kind" in new else self.state(log)
            core = {"v": 1, "log": log, "seq": st["seq"], "prev": st["head"], "kind": action, "by": by, "body": body}
            return self.add_event(core, self.keys.public, sign(self.keys.authority, "event", core), **new)

    def _count_use(self, log: str, st: dict) -> None:
        for t in st["turns"]:
            for s in t["segments"]:
                if "read" in s:
                    self.db.execute("INSERT OR IGNORE INTO usage VALUES(?,?,?,?)", (s["read"], log, t["by"], int(st["winner"] == t["side"])))

    def record(self, log: str) -> dict:
        """Everything needed to check a debate without this server: its events, the cards read, and proof that each
        event is on the chain. Whoever holds it can read the debate, so only its members are given it."""
        with self.lock:
            events, proofs = self._proven(log)
            used = {s["read"] for e in events for s in e["core"]["body"].get("segments", []) if "read" in s}
            return {"format": "scythe-arena-record/1", "log": log, "authority": self.keys.public, "events": events, "proofs": proofs,
                    "people": self._people({e["core"]["by"] for e in events} | set(self.confirms(log))), "confirms": self.confirms(log),
                    "cards": [self.card(n) for n in sorted(used)]}

    def _proven(self, log: str) -> tuple[list[dict], list[dict]]:
        events = self.events(log)
        return events, [self._proof(r["height"], rules.event_digest(e)) for r, e in zip(self.all("SELECT height FROM events WHERE log=? ORDER BY seq", log), events)]

    def _proof(self, height: int, digest_: str, kind: str = "commit") -> dict:
        b = self._block(self.one("SELECT * FROM blocks WHERE height=?", height))
        i = b["txs"].index({"type": kind, "digest": digest_})
        return {"header": b["header"], "hash": b["hash"], "sig": b["sig"], "path": merkle_path(b["txs"], i)}

    def bracket(self, log: str) -> dict:
        """A tournament's record, for its members. Its matches stay private: `ends` proves only that each match's deciding
        event was sealed before the result that names it. What that event says is in the match's own record."""
        with self.lock:
            events, proofs = self._proven(log)
            ends = {}
            for b in (e["core"]["body"] for e in events if e["core"]["kind"] in rules.OUTCOMES):
                last = self.one("SELECT height FROM events WHERE log=? ORDER BY seq DESC LIMIT 1", b["debate"])
                ends[b["match"]] = self._proof(last["height"], b["ended"])
            return {"format": "scythe-arena-tournament/1", "log": log, "authority": self.keys.public, "events": events, "proofs": proofs, "ends": ends,
                    "people": self._people(e["core"]["by"] for e in events),
                    "confirms": {b["match"]: self.confirms(b["debate"]) for b in (e["core"]["body"] for e in events if e["core"]["kind"] in rules.OUTCOMES)}}

    # ------------------------------------------------------------ invitations

    def invite(self, log: str, roles: list[str]) -> None:
        codes = {r: new_code() for r in roles}
        with self.write():
            for role, code in codes.items():
                self.db.execute("INSERT INTO codes VALUES(?,?,?)", (code_hash(code), log, role))
            self.db.execute("UPDATE logs SET codes=? WHERE id=?", (seal(self._key(log), codes, f"codes/{log}"), log))

    def codes(self, log: str) -> dict:
        """Codes still open, for whoever made the record to pass on."""
        r = self.one("SELECT codes FROM logs WHERE id=?", log)
        if not r["codes"]:
            return {}
        live = {x["role"] for x in self.all("SELECT role FROM codes WHERE log=?", log)}
        return {k: v for k, v in unseal(self._key(log), r["codes"], f"codes/{log}").items() if k in live}

    def by_code(self, code: str):
        return self.one("SELECT log, role FROM codes WHERE hash=?", code_hash(code))

    def spend(self, code: str) -> None:
        self.db.execute("DELETE FROM codes WHERE hash=?", (code_hash(code),))

    # ------------------------------------------------------------ the library

    def _card(self, r) -> dict:
        return {**json.loads(r["record"]), "id": r["id"], "digest": r["digest"], "status": r["status"], "owner": r["owner"]}

    def card(self, n: int) -> dict | None:
        r = self.one("SELECT * FROM cards WHERE id=?", n)
        if not r:
            return None
        c = self._card(r)
        c.pop("owner"), c.pop("status")
        return c

    def public_cards(self) -> list[dict]:
        return [self._card(r) for r in self.all("SELECT * FROM cards WHERE status='public' ORDER BY id")]

    def usable(self, topic: str, handle: str | None = None) -> dict[int, dict]:
        """The cards someone may read in a debate on a topic: the library's, and their own."""
        return {r["id"]: self._card(r) for r in self.all(
            "SELECT * FROM cards WHERE topic=? AND (status='public' OR owner=?) ORDER BY id", topic, handle)}

    def add_cards(self, cards: list[dict], owner: str | None, status: str) -> list[int]:
        """Save checked cards. Public ones go on the chain: one by its digest, several by the Merkle root of theirs."""
        ids, fresh = [], []
        with self.write():
            for c in cards:
                record = {k: c[k] for k in C.FIELDS}
                d = C.card_digest(record)
                if have := self.one("SELECT id FROM cards WHERE digest=? AND (status='public' OR owner IS ?)", d, owner):
                    ids.append(have["id"])
                    continue
                ids.append(self.db.execute("INSERT INTO cards(digest, topic, side, record, owner, status) VALUES(?,?,?,?,?,?)",
                                           (d, c["topic"], c["side"], json.dumps(record, ensure_ascii=False), owner, status)).lastrowid)
                fresh.append(d)
            if status == "public" and fresh:
                self._append([{"type": "library", "root": merkle_root(fresh), "count": len(fresh)}] if len(fresh) > 1 else [{"type": "card", "digest": fresh[0]}])
        return ids

    def set_status(self, n: int, status: str) -> None:
        with self.write():
            r = self.one("SELECT digest FROM cards WHERE id=?", n)
            if status == "public":
                if self.one("SELECT 1 FROM cards WHERE digest=? AND status='public'", r["digest"]):
                    raise rules.Broken("the library has that card already")
                self._append([{"type": "card", "digest": r["digest"]}])
            self.db.execute("UPDATE cards SET status=? WHERE id=?", (status, n))

    def use(self) -> dict[int, dict]:
        """How often each card has been read, once enough different rounds have read it to say so."""
        return {r["card"]: {"rounds": r["n"], "won": r["w"]} for r in self.all(
            "SELECT card, COUNT(*) n, SUM(won) w FROM usage GROUP BY card HAVING COUNT(DISTINCT log) >= ?", SHOW_USE_AT)}

    def load_library(self, path: Path) -> int:
        """Bring in a library file. Cards already here are left alone, so it is safe to run on every start."""
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cards = []
        with self.write():
            before = self.one("SELECT COUNT(*) n FROM cards")["n"]
            for r in rows:
                motion = r["topic"]
                self.db.execute("INSERT OR IGNORE INTO topics VALUES(?,?)", (slug(motion), motion))
                r = {**r, "topic": slug(motion), "tag": r["tag"] or "Analytic"}
                cards.append(C.clean_card(r))
            self.add_cards(cards, None, "public")
            return self.one("SELECT COUNT(*) n FROM cards")["n"] - before
