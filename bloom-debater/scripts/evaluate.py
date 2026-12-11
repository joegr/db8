"""Evaluation against IBM's own benchmark (ibm-research/debate_speeches).

  1. calibrate : the judge (Qwen3-8B, not BLOOM's family) rates IBM speeches that crowds rated;
                 report Spearman correlation and whether it ranks the sources as humans did.
  2. opening   : on held-out motions, the judge rates our opening, BLOOM alone, and IBM's
                 Project Debater, GPT-2 and human-expert speeches for the same motion.
  3. rebuttal  : our system argues against IBM's human-expert speech (con side), vs BLOOM alone.

  .venv/bin/python scripts/evaluate.py calibrate opening rebuttal --motions 8
Results go to results/.
"""
import argparse, json, random, re, statistics, sys, time
from pathlib import Path
import pyarrow.parquet as pq
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from debater import config, llm  # noqa: E402

OUT = ROOT / "results"
SPEECHES = ROOT / "data/ibm/speeches.parquet"
random.seed(7)

OPENING_Q = ("Here is an opening speech in a debate on the motion \"{motion}\".\n\n---\n{speech}\n---\n\n"
             "On a scale of 1 to 5, how much do you agree with this statement: \"This is a good opening speech "
             "supporting the motion.\" 1 = strongly disagree, 5 = strongly agree. Judge content, argument quality, "
             "evidence, structure and clarity. Answer with a single digit only.")
REBUT_Q = ("In a debate on the motion \"{motion}\", one speaker argued:\n\n---\n{opp}\n---\n\nThe other speaker replied:"
           "\n\n---\n{speech}\n---\n\nOn a scale of 1 to 5, how much do you agree: \"The reply is a good rebuttal: it "
           "directly answers the first speaker's main arguments with sound reasoning or evidence.\" 1 = strongly "
           "disagree, 5 = strongly agree. Answer with a single digit only.")


def mean(x):
    x = json.loads(x) if isinstance(x, str) else x
    return sum(x) / len(x) if x else None


def strip(s):
    return re.sub(r"\s*\[\d+\]", "", s or "").strip()


def load(name):
    """Results so far: an interrupted run picks up where it stopped."""
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else []


def save(name, results):
    (OUT / name).write_text(json.dumps(results, indent=1))


def unload(model):
    """Free a model's memory before loading another (BLOOM and the judge are ~6 GB each)."""
    import httpx
    httpx.post(f"{config.OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)


def judge(prompt: str) -> int | None:
    out = llm.chat(config.JUDGE_MODEL, prompt, max_tokens=8)
    m = re.search(r"[1-5]", out)
    return int(m.group()) if m else None


def rows():
    return pq.read_table(SPEECHES).to_pylist()


def calibrate(n_per_source=10):
    rs = [r for r in rows() if r["motion_set"] == "Pipeline-set-1" and r["text"]]
    sources = ["Human expert", "Project Debater", "Arg-Human2", "Arg-GPT2", "Speech-GPT2", "Summit"]
    sample = [r for s in sources for r in random.sample([r for r in rs if r["source"] == s], n_per_source)]
    out = []
    for i, r in enumerate(sample):
        j = judge(OPENING_Q.format(motion=r["topic"], speech=r["text"]))
        out.append({"source": r["source"], "topic": r["topic"], "human": mean(r["goodopeningspeech"]), "judge": j})
        print(f"  calibrate {i + 1}/{len(sample)} {r['source']}: human {out[-1]['human']:.2f} judge {j}", flush=True)
    ok = [o for o in out if o["judge"] is not None]
    rho = spearmanr([o["human"] for o in ok], [o["judge"] for o in ok])
    by = {s: {"human": statistics.mean(o["human"] for o in ok if o["source"] == s),
              "judge": statistics.mean(o["judge"] for o in ok if o["source"] == s)} for s in sources}
    src_rho = spearmanr([by[s]["human"] for s in sources], [by[s]["judge"] for s in sources])
    return {"n": len(ok), "spearman_speech": float(rho.statistic), "p": float(rho.pvalue),
            "spearman_source_means": float(src_rho.statistic), "by_source": by, "items": out}


def bloom_alone_opening(motion):
    return llm.generate(f"You are a champion debater. Write an opening speech of about 400 words supporting the motion "
                        f"\"{motion}\". Give three arguments with evidence.", max_tokens=650, temperature=0.7, seed=1)


def bloom_alone_rebuttal(motion, opp):
    return llm.generate(f"You are a champion debater arguing against the motion \"{motion}\". Your opponent said:\n\n"
                        f"{opp[:2500]}\n\nWrite a rebuttal of about 300 words that answers their main arguments.",
                        max_tokens=500, temperature=0.7, seed=1)


def eval_motions(n):
    rs = [r for r in rows() if r["motion_set"] == "Eval-2" and r["text"]]
    by = {}
    for r in rs:
        by.setdefault(r["topic"], {})[r["source"]] = r
    # Prefer motions with a human expert speech, then any with Project Debater and GPT-2.
    full = [t for t, v in by.items() if {"Project Debater", "Speech-GPT2", "Human expert"} <= set(v)]
    rest = [t for t, v in by.items() if {"Project Debater", "Speech-GPT2"} <= set(v) and t not in full]
    random.Random(7).shuffle(rest)
    return [(t, by[t]) for t in (full + rest)[:n]]


def opening(n):
    from debater.engine import Debate
    results = load("opening.json")
    done = {r["motion"] for r in results}
    for k, (motion, ibm) in enumerate(eval_motions(n)):
        if motion in done:
            continue
        print(f"[{k + 1}/{n}] {motion}", flush=True)
        t = time.time()
        d = Debate(motion, "pro", exclude_same_topic=True, log=lambda m: None)
        d.prep(start_drafting=False)
        d.pool.settle(("case",), timeout=400, attempts=2)
        ours = d.opening(settle_timeout=0)
        took = time.time() - t
        alone = bloom_alone_opening(motion)
        entries = {"ours": strip(ours.text), "bloom_alone": alone}
        for src, key in (("Project Debater", "project_debater"), ("Speech-GPT2", "gpt2"), ("Human expert", "human_expert")):
            if src in ibm:
                entries[key] = ibm[src]["text"]
        human = {key: mean(ibm[src]["goodopeningspeech"]) for src, key in
                 (("Project Debater", "project_debater"), ("Speech-GPT2", "gpt2"), ("Human expert", "human_expert")) if src in ibm}
        paras = [p for p in ours.paragraphs if p.heading not in ("Introduction", "Conclusion")]
        results.append({"motion": motion, "judge": None, "ibm_crowd": human, "seconds": round(took),
                        "words": {k: len(v.split()) for k, v in entries.items()}, "citations": len(ours.sources),
                        "bloom_paragraphs": sum(p.method == "bloom" for p in paras), "paragraphs": len(paras),
                        "excluded_kb_topics": sorted(d.excluded_topics), "text": entries})
        d.stop(); d.trace.close()
        print(f"   {round(took)} s, {len(ours.sources)} citations, {results[-1]['bloom_paragraphs']}/{len(paras)} points by BLOOM", flush=True)
        save("opening.json", results)
    unload(config.BLOOM_MODEL)
    for r in results:
        if r["judge"] is None:
            r["judge"] = {key: judge(OPENING_Q.format(motion=r["motion"], speech=txt)) for key, txt in r["text"].items()}
            print(f"   {r['motion']}: {r['judge']}", flush=True)
            save("opening.json", results)
    unload(config.JUDGE_MODEL)
    return results


def rebuttal(n):
    from debater.engine import Debate
    results = load("rebuttal.json")
    done = {r["motion"] for r in results}
    motions = [(m, ibm) for m, ibm in eval_motions(n * 3) if "Human expert" in ibm][:n]
    for k, (motion, ibm) in enumerate(motions):
        if motion in done:
            continue
        opp = ibm["Human expert"]["text"]
        print(f"[{k + 1}/{len(motions)}] rebut: {motion}", flush=True)
        d = Debate(motion, "con", exclude_same_topic=True, log=lambda m: None)
        d.prep(start_drafting=False)
        d.pool.settle(("answer",), timeout=600, attempts=1)        # frontlines drafted before the round
        t = time.time()
        ours = d.rebuttal(opp)
        took = time.time() - t
        alone = bloom_alone_rebuttal(motion, opp)
        flow = d.flow[-1]
        entries = {"ours": strip(ours.text), "bloom_alone": alone}
        refutes = [s.best.checks.get("refutes_claim") for s in d.pool.slots.values() if s.spoken and s.best and s.best.method == "bloom"]
        results.append({"motion": motion, "judge": None, "opp": opp, "claims_found": len(flow["opponent_claims"]),
                        "answered": len(flow["answered"]), "seconds_to_speak": round(took, 1),
                        "how": [p.checks.get("how") for p in ours.paragraphs if p.checks],
                        "refutes_claim": refutes, "text": entries, "opponent_claims": flow["opponent_claims"]})
        d.stop(); d.trace.close()
        print(f"   answered {len(flow['answered'])} of {len(flow['opponent_claims'])} claims in {took:.1f}s", flush=True)
        save("rebuttal.json", results)
    unload(config.BLOOM_MODEL)
    for r in results:
        if r["judge"] is None:
            r["judge"] = {key: judge(REBUT_Q.format(motion=r["motion"], opp=r["opp"][:3000], speech=txt)) for key, txt in r["text"].items()}
            print(f"   {r['motion']}: {r['judge']}", flush=True)
            save("rebuttal.json", results)
    unload(config.JUDGE_MODEL)
    return results


def summary():
    s = {}
    for name in ("calibration", "opening", "rebuttal"):
        p = OUT / f"{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        if name != "calibration":
            d = [r for r in d if r["judge"]]
        if name == "calibration":
            s[name] = {k: d[k] for k in ("n", "spearman_speech", "p", "spearman_source_means", "by_source")}
        else:
            keys = sorted({k for r in d for k in r["judge"]})
            s[name] = {k: round(statistics.mean(r["judge"][k] for r in d if r["judge"].get(k) is not None), 2) for k in keys}
            s[name]["n_motions"] = len(d)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["calibrate", "opening", "rebuttal", "summary"])
    ap.add_argument("--motions", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for w in a.what:
        if w == "calibrate" and not (OUT / "calibration.json").exists():
            (OUT / "calibration.json").write_text(json.dumps(calibrate(), indent=1))
        elif w == "opening":
            opening(a.motions)
        elif w == "rebuttal":
            rebuttal(max(1, a.motions // 2))
    summary()
