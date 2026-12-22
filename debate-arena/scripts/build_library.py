"""Build library/baseline.jsonl: the shared library a fresh arena starts with.

For each motion in IBM's ArgQ-Rank-30k set (human-rated arguments, both sides) this makes two kinds of card:

  evidence   A paragraph of a Wikipedia article, word for word, with the sentence that argues a side marked to be read.
             A sentence is kept only if bloom-debater's stance classifier and a local model, asked separately, agree on
             its side. The model also writes the tag. The card's words are never the model's.
  analytic   One of the highest-rated crowd arguments for that side: reasoning, not evidence, and labelled so.

Run it with bloom-debater's environment, from that project's folder (it reads its data and classifiers, and writes nothing there):

    cd ~/scratch/bloom-debater && .venv/bin/python <arena>/scripts/build_library.py <arena>/library

It resumes: finished motions are kept in <out>/work/. Needs Ollama with qwen3:8b. Reads Wikipedia at its anonymous pace.
"""
import csv, json, re, sys, collections
from pathlib import Path
import httpx

sys.path.insert(0, str(Path.cwd()))
from debater import mining                                          # noqa: E402
from debater.corpus import SKIP_SECTIONS, Wikipedia, sentences  # noqa: E402

OUT = Path(sys.argv[1]); WORK = OUT / "work"; WORK.mkdir(parents=True, exist_ok=True)
PER_SIDE, ANALYTICS, CANDIDATES = 6, 6, 14
# Left out: its CON side would put Holocaust denial in a starter library.
SKIP = {"Holocaust denial should be a criminal offence"}

PAGES = {
 "We should abandon marriage": ["Marriage", "Criticism of marriage"],
 "We should adopt a multi-party system": ["Multi-party system", "Two-party system"],
 "Assisted suicide should be a criminal offence": ["Assisted suicide", "Euthanasia"],
 "We should abolish safe spaces": ["Safe space", "Trigger warning"],
 "We should ban naturopathy": ["Naturopathy", "Alternative medicine"],
 "Surrogacy should be banned": ["Surrogacy", "Commercial surrogacy in India"],
 "We should ban cosmetic surgery": ["Plastic surgery", "Body dysmorphic disorder"],
 "We should abolish capital punishment": ["Capital punishment", "Capital punishment debate in the United States"],
 "We should ban cosmetic surgery for minors": ["Plastic surgery", "Breast augmentation"],
 "We should legalize sex selection": ["Sex selection", "Sex-selective abortion"],
 "We should fight urbanization": ["Urbanization", "Urban sprawl"],
 "We should oppose collectivism": ["Collectivism", "Individualism"],
 "We should subsidize student loans": ["Student debt", "Student loans in the United States"],
 "We should limit executive compensation": ["Executive compensation", "Executive compensation in the United States"],
 "We should introduce compulsory voting": ["Compulsory voting", "Voter turnout"],
 "We should fight for the abolition of nuclear weapons": ["Nuclear disarmament", "Deterrence theory", "Nuclear weapons debate"],
 "We should legalize organ trade": ["Organ trade", "Kidney trade in Iran"],
 "We should subsidize stay-at-home dads": ["Stay-at-home dad", "Parental leave"],
 "We should limit judicial activism": ["Judicial activism", "Judicial review"],
 "We should prohibit flag burning": ["Flag desecration", "Flag Desecration Amendment"],
 "We should adopt gender-neutral language": ["Gender-neutral language", "Gender neutrality in languages with grammatical gender"],
 "We should ban telemarketing": ["Telemarketing", "Robocall"],
 "We should subsidize Wikipedia": ["Reliability of Wikipedia", "Criticism of Wikipedia", "Wikimedia Foundation"],
 "We should end racial profiling": ["Racial profiling", "Racial profiling in the United States"],
 "We should stop the development of autonomous cars": ["Self-driving car", "Impact of self-driving cars"],
 "We should legalize polygamy": ["Polygamy", "Legality of polygamy"],
 "We should abandon television": ["Television", "Social aspects of television"],
 "Homeschooling should be banned": ["Homeschooling", "Homeschooling in the United States"],
 "We should legalize prostitution": ["Prostitution", "Decriminalization of sex work"],
 "We should end mandatory retirement": ["Mandatory retirement", "Ageism"],
 "Entrapment should be legalized": ["Entrapment", "Sting operation"],
 "We should abolish intellectual property rights": ["Intellectual property", "Criticism of patents"],
 "We should abolish the right to keep and bear arms": ["Right to keep and bear arms", "Gun control"],
 "The vow of celibacy should be abandoned": ["Clerical celibacy in the Catholic Church", "Celibacy"],
 "Homeopathy brings more harm than good": ["Homeopathy", "Evidence and efficacy of homeopathy"],
 "We should subsidize vocational education": ["Vocational education", "Apprenticeship"],
 "We should close Guantanamo Bay detention camp": ["Guantanamo Bay detention camp"],
 "Foster care brings more harm than good": ["Foster care", "Foster care in the United States"],
 "We should ban the use of child actors": ["Child actor", "Child labour"],
 "We should ban whaling": ["Whaling", "Whaling in Japan"],
 "We should abolish zoos": ["Zoo", "Captivity (animal)"],
 "We should adopt an austerity regime": ["Austerity", "Expansionary fiscal contraction"],
 "We should end affirmative action": ["Affirmative action", "Affirmative action in the United States"],
 "We should subsidize journalism": ["Decline of newspapers", "Public broadcasting"],
 "We should cancel pride parades": ["Pride parade", "Gay pride"],
 "We should end the use of economic sanctions": ["Economic sanctions", "Sanctions against Iraq"],
 "We should subsidize embryonic stem cell research": ["Embryonic stem cell", "Stem cell controversy"],
 "We should subsidize space exploration": ["Space exploration", "NASA spin-off technologies"],
 "We should ban fast food": ["Fast food", "Criticism of fast food"],
 "We should adopt a zero-tolerance policy in schools": ["Zero-tolerance policies in schools", "School-to-prison pipeline"],
 "Intelligence tests bring more harm than good": ["Intelligence quotient", "IQ classification"],
 "Payday loans should be banned": ["Payday loan", "Payday loans in the United States"],
 "Blockade of the Gaza Strip should be ended": ["Blockade of the Gaza Strip"],
 "We should ban human cloning": ["Human cloning", "Ethics of cloning"],
 "We should ban the Church of Scientology": ["Scientology controversies", "Scientology and law"],
 "We should abandon the use of school uniform": ["School uniform", "School uniforms in the United States"],
 "We should prohibit women in combat": ["Women in combat", "Women in the military"],
 "The use of public defenders should be mandatory": ["Public defender", "Public defender (United States)"],
 "We should ban factory farming": ["Intensive animal farming", "Factory farming"],
 "We should adopt libertarianism": ["Libertarianism", "Criticism of libertarianism"],
 "We should abolish the three-strikes laws": ["Three-strikes law", "Incarceration in the United States"],
 "We should prohibit school prayer": ["School prayer", "School prayer in the United States"],
 "We should ban targeted killing": ["Targeted killing", "Drone warfare"],
 "We should legalize cannabis": ["Legalization of non-medical cannabis in the United States", "Legality of cannabis", "Effects of legalized cannabis"],
 "We should adopt atheism": ["Atheism", "Criticism of atheism"],
 "We should ban private military companies": ["Private military company", "Mercenary"],
 "Social media brings more harm than good": ["Social media", "Social media and suicide"],
 "We should ban algorithmic trading": ["Algorithmic trading", "High-frequency trading"],
 "We should ban missionary work": ["Christian mission", "Missionary"],
 "We should abolish the Olympic Games": ["Olympic Games", "Cost of the Olympic Games"],
}


def ask(motion: str, passage: str, sentence: str) -> dict:
    """A second opinion on the side, and a tag. JSON, or {}."""
    prompt = (f'Debate motion: "{motion}"\n\nA passage from an encyclopedia:\n"""{passage}"""\n\nThe sentence a debater would read aloud:\n"{sentence}"\n\n'
              'Which side of the motion does that sentence give a reason for? "pro" (for the motion), "con" (against it) or "neither" '
              '(only background, a definition, or no clear reason). Then write a debate tag for it: one claim of 6 to 14 words that '
              'the sentence itself fully supports, claiming nothing more than it says.\nReply with only JSON: {"side": "pro|con|neither", "tag": "..."}')
    r = httpx.post("http://localhost:11434/api/chat", timeout=900, json={
        "model": "qwen3:8b", "stream": False, "keep_alive": "30m", "think": False, "format": "json", "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 90},
        "messages": [{"role": "user", "content": prompt}]})
    try:
        d = json.loads(r.json()["message"]["content"])
        return d if isinstance(d, dict) else {}
    except (ValueError, KeyError):
        return {}


def paragraphs(title: str, text: str):
    """(section, paragraph) of an article, without its reference sections."""
    section, skip = "", False
    for block in re.split(r"\n+", text):
        block = block.strip()
        h = re.match(r"^=+\s*(.*?)\s*=+$", block)
        if h:
            section, skip = h.group(1), bool(SKIP_SECTIONS.match(h.group(1)))
        elif block and not skip:
            yield section, block


def window(par: str, sent: str) -> str:
    """The sentence with up to two sentences either side, exactly as the article runs."""
    sents = sentences(par)
    i = next(k for k, s in enumerate(sents) if s == sent)
    lo, hi = max(0, i - 2), min(len(sents), i + 3)
    a = par.find(sents[lo]); b = par.find(sents[hi - 1], par.find(sent)) + len(sents[hi - 1])
    return par[a:b]


def main():
    args = collections.defaultdict(lambda: {"pro": [], "con": []})
    for part in ("train", "dev", "test"):
        for r in csv.DictReader(open(f"data/ibm/argq_{part}.csv", encoding="utf-8")):
            if float(r["stance_WA_conf"]) >= 0.9 and int(r["stance_WA"]) != 0:
                args[r["topic"]]["pro" if int(r["stance_WA"]) == 1 else "con"].append((float(r["WA"]), r["argument"].strip()))
    wiki = Wikipedia(cache_dir=WORK / "wiki")
    for n, topic in enumerate(t for t in args if t not in SKIP):
        done = WORK / (re.sub(r"\W+", "-", topic.lower()).strip("-") + ".jsonl")
        if done.exists():
            continue
        found, seen = [], set()
        for title in PAGES[topic]:
            for section, par in paragraphs(title, wiki.page_text(title)):
                for s in sentences(par):
                    if 10 <= len(s.split()) <= 60 and s not in seen and not mining.DANGLING.match(s) and mining.EFFECT.search(s) \
                            and "displaystyle" not in s and s in par:
                        seen.add(s); found.append((title, section, par, s))
        cards = []
        if found:
            st = mining.stance([f[3] for f in found], topic)
            q = mining.quality([f[3] for f in found], topic)
            for side, col in (("con", mining.CON), ("pro", mining.PRO)):
                order = sorted((i for i in range(len(found)) if st[i][col] >= 0.8), key=lambda i: -(st[i][col] + q[i] + 0.3 * mining.evidence_cue(found[i][3])))
                kept, used = 0, collections.Counter()
                for i in order[:CANDIDATES]:
                    title, section, par, s = found[i]
                    if kept == PER_SIDE or used[par]:
                        continue
                    text = window(par, s)
                    d = ask(topic, text, s)
                    tag = re.sub(r"\s+", " ", str(d.get("tag", ""))).strip().rstrip(".")
                    if d.get("side") != side or not 4 <= len(tag.split()) <= 20:
                        continue
                    a = text.find(s); u = lambda k: len(text[:k].encode("utf-16-le")) // 2
                    cards.append({"kind": "evidence", "topic": topic, "side": side, "block": section or "Overview", "tag": tag,
                                  "cite": f"Wikipedia, “{title}”", "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"), "text": text,
                                  "spans": [{"label": "highlight", "key": "sc", "style": "highlight", "start_char": u(a), "end_char": u(a + len(s))}]})
                    used[par] += 1; kept += 1
        for side in ("pro", "con"):
            kept = []
            for wa, text in sorted(args[topic][side], reverse=True):
                words = set(re.findall(r"[a-z]{4,}", text.lower()))
                if len(kept) == ANALYTICS:
                    break
                if 10 <= len(text.split()) and text.isprintable() and all(len(words & w) / max(1, len(words | w)) < 0.4 for w, _ in kept):
                    kept.append((words, text))
            cards += [{"kind": "analytic", "topic": topic, "side": side, "block": "Analytics", "tag": "", "cite": "Crowd argument, IBM Debater ArgQ-Rank-30k (2020)",
                       "url": "https://research.ibm.com/haifa/dept/vst/debating_data.shtml", "text": t, "spans": []} for _, t in kept]
        done.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cards), encoding="utf-8")
        c = collections.Counter((x["kind"], x["side"]) for x in cards)
        print(n + 1, topic, dict(c), flush=True)
    print("Every motion is cut. Next: audit_library.py, then collect_library.py.")


main()
