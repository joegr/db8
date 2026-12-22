"""A second, stricter look at the evidence build_library.py cut: would the marked sentence, read aloud, help its side?

Asks the local model blind (it isn't told which side the card is filed under) and drops a card unless it names the same
side and calls the reason direct. Verdicts are kept in library/work/audit.json, so it can run again as motions finish.
"""
import json, sys
from pathlib import Path
import httpx

WORK = Path(__file__).resolve().parent.parent / "library" / "work"
SEEN = WORK / "audit.json"
PROMPT = '''Debate motion: "{topic}"
PRO wants this motion adopted. CON wants it rejected.

One debater reads this sentence aloud as evidence:
"{words}"

First say in one short sentence what a judge would learn from it about whether to adopt the motion. Then decide:
- "side": which side it helps, "pro" or "con", or "neither"
- "strength": 3 if it directly gives a harm, benefit, failure or finding that is a reason for that side; 2 if the link needs one obvious step; 1 if it is only background, history, law, definition or description, or could be read either way; 0 if irrelevant.
Reply with only JSON: {{"learn": "...", "side": "...", "strength": 0}}'''


def main():
    seen = json.loads(SEEN.read_text()) if SEEN.exists() else {}
    for f in sorted(WORK.glob("*.jsonl")):
        for c in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if c["kind"] != "evidence":
                continue
            s = c["spans"][0]
            words = c["text"].encode("utf-16-le")[s["start_char"] * 2:s["end_char"] * 2].decode("utf-16-le")
            key = f"{c['topic']}|{words}"
            if key in seen:
                continue
            r = httpx.post("http://localhost:11434/api/chat", timeout=900, json={"model": "qwen3:8b", "stream": False, "keep_alive": "30m", "think": False, "format": "json",
                "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 120}, "messages": [{"role": "user", "content": PROMPT.format(topic=c["topic"], words=words)}]})
            try:
                d = json.loads(r.json()["message"]["content"])
                seen[key] = {"side": d["side"], "strength": int(d["strength"])}
            except (ValueError, KeyError, TypeError):
                seen[key] = {"side": "neither", "strength": 0}
            seen[key]["keep"] = seen[key]["side"] == c["side"] and seen[key]["strength"] >= 2 and not words.rstrip().endswith(":")
            if "-v" in sys.argv:
                print("KEEP" if seen[key]["keep"] else "drop", seen[key]["side"], seen[key]["strength"], "| filed", c["side"], "|", c["topic"], "|", words[:150], flush=True)
        SEEN.write_text(json.dumps(seen, ensure_ascii=False, indent=0))
    print(sum(v["keep"] for v in seen.values()), "of", len(seen), "kept")


main()
