"""A full debate in the terminal: our opening, an AI opponent's opening, our rebuttal, our closing.

  .venv/bin/python scripts/demo.py "We should subsidize preschool" pro
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from debater.engine import Debate  # noqa: E402
from debater.graph import build  # noqa: E402


def show(title, speech, t):
    print(f"\n{'=' * 80}\n{title}  ({speech.words} words, {time.time() - t:.0f} s)\n{'=' * 80}")
    for p in speech.paragraphs:
        print(f"\n[{p.method}] {p.text}")
    for s in speech.sources:
        print(f"  [{s.n}] {s.title}: {s.url}")


motion = sys.argv[1] if len(sys.argv) > 1 else "We should subsidize preschool"
side = sys.argv[2] if len(sys.argv) > 2 else "pro"
t = time.time()
us = Debate(motion, side, log=lambda m: print("  ·", m))
us.prep(start_drafting=False)
print(f"prep {time.time() - t:.0f} s: {us.timings}")

them = Debate(motion, "con" if side == "pro" else "pro", log=lambda m: print("  · [them]", m))
them.args = us.args
them.graph = build([a for a in us.args if a.p_off < 0.5])
them._case_slots()
them._frontline_slots()
us.pool.start()        # only now: both sides' preparation also needs BLOOM
t = time.time(); us.pool.settle(("case", "answer"), timeout=360); print(f"drafting time {time.time() - t:.0f} s")

t = time.time(); show("OUR OPENING", us.opening(), t)
t = time.time(); opp = them.opening(); show("THEIR OPENING", opp, t)
print("\nDrafts queue after their speech (probe):")
for s in us.pool.probe(opp.text)[:8]:
    b = s.best
    print(f"  {s.salience:.2f}  {s.id:28s} {b.method + ' v' + str(b.version) if b else '-':14s} {s.label[:60]}")
t = time.time(); show("OUR REBUTTAL", us.rebuttal(opp.text), t)
t = time.time(); show("OUR CLOSING", us.closing(), t)
us.stop()
us.trace.close(); them.trace.close()
print(f"\nTraces:\n  {us.trace.dir}/debate.md\n  {them.trace.dir}/debate.md")
