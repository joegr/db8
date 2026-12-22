"""Write library/baseline.jsonl from what build_library.py has finished so far. Motions it hasn't reached get their
analytics now, and their evidence when it does. Safe to run at any time; the arena adds only cards it doesn't have.

    python scripts/collect_library.py <folder with IBM's argq_*.csv>
"""
import ast, collections, csv, json, re, sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "library"
src = (Path(__file__).parent / "build_library.py").read_text(encoding="utf-8")
SKIP = ast.literal_eval(re.search(r"^SKIP = (.*)$", src, re.M).group(1))
args = collections.defaultdict(lambda: {"pro": [], "con": []})
for part in ("train", "dev", "test"):
    for r in csv.DictReader(open(Path(sys.argv[1]) / f"argq_{part}.csv", encoding="utf-8")):
        if float(r["stance_WA_conf"]) >= 0.9 and int(r["stance_WA"]) != 0:
            args[r["topic"]]["pro" if int(r["stance_WA"]) == 1 else "con"].append((float(r["WA"]), r["argument"].strip()))
audit = OUT / "work" / "audit.json"         # evidence goes in only once audit_library.py has passed it
seen = json.loads(audit.read_text(encoding="utf-8")) if audit.exists() else {}


def read(c):
    s = c["spans"][0]
    return c["text"].encode("utf-16-le")[s["start_char"] * 2:s["end_char"] * 2].decode("utf-16-le")


ABBR = re.compile(r"(?:\b(?:e\.g|i\.e|etc|cf|vs|v|c|ca|Dr|Mr|Mrs|Ms|St|No|Inc|Ltd|Jr|Sr|al|approx|[A-Z])|\b[A-Z]\.[A-Z])\.$")


def whole(c):
    """The marked line is a sentence from its beginning to its end. A sentence cut at "(e.g." can say the opposite of its source."""
    line, text = read(c).strip(), c["text"]
    before = text[:text.find(line)].rstrip()
    starts = not before or (before[-1] in ".!?\"”)]" and not ABBR.search(before))
    ends = re.search(r"[.!?][\"”)\]]*$", line) and not ABBR.search(line)
    return bool(starts and ends and re.match(r"[\"“(\[]?[A-Z0-9]", line) and line.count("(") == line.count(")"))


rows, cut, dropped = [], 0, 0
for topic in sorted(t for t in args if t not in SKIP):
    done = OUT / "work" / (re.sub(r"\W+", "-", topic.lower()).strip("-") + ".jsonl")
    if done.exists():
        cards = [json.loads(ln) for ln in done.read_text(encoding="utf-8").splitlines()]
        good = [c for c in cards if c["kind"] != "evidence" or (whole(c) and seen.get(f"{topic}|{read(c)}", {}).get("keep"))]
        rows += [json.dumps(c, ensure_ascii=False) for c in good]
        cut += any(c["kind"] == "evidence" for c in good); dropped += len(cards) - len(good)
        continue
    for side in ("pro", "con"):
        kept = []
        for _, text in sorted(args[topic][side], reverse=True):
            words = set(re.findall(r"[a-z]{4,}", text.lower()))
            if len(kept) < 6 and len(text.split()) >= 10 and text.isprintable() and all(len(words & w) / max(1, len(words | w)) < 0.4 for w in kept):
                kept.append(words)
                rows.append(json.dumps({"kind": "analytic", "topic": topic, "side": side, "block": "Analytics", "tag": "", "cite": "Crowd argument, IBM Debater ArgQ-Rank-30k (2020)",
                                        "url": "https://research.ibm.com/haifa/dept/vst/debating_data.shtml", "text": text, "spans": []}, ensure_ascii=False))
(OUT / "baseline.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"{len(rows)} cards; evidence for {cut} motions; {dropped} cards not passed by the audit")
