"""Tests that need no LLM: parsing, retrieval maths, Scythe offsets, draft selection, graph extraction."""
import numpy as np
import pytest
from debater import motion, retrieval, scythe, speech
from debater.corpus import Passage, passages_from_page
from debater.drafts import Draft, DraftPool, Slot
from debater.frontlines import prompt_for, Position
from debater.mining import Argument


def arg(text, pro=0.8, con=0.1, kind="wiki", vec=None):
    v = vec if vec is not None else np.ones(384, dtype=np.float32) / np.sqrt(384)
    return Argument(Passage(text[:8], text, text, "T", "", "u", kind), pro, con, 0.1, 0.6, 0.5, 0.5, v)


@pytest.mark.parametrize("text,action,concept,contrast", [
    ("We should subsidize preschool", "subsidize", "preschool", "cut funding for preschool"),
    ("This house would ban the sale of violent video games", "ban", "sale of violent video games", "legalize sale of violent video games"),
    ("Assisted suicide should be a criminal offence", "", "assisted suicide", None),
    ("We should abandon marriage", "abandon", "marriage", "keep marriage"),
])
def test_motion_parse(text, action, concept, contrast):
    m = motion.parse(text)
    assert (m.action, m.concept, m.contrast) == (action, concept, contrast)
    assert m.queries[0] == text and len(set(q.lower() for q in m.queries)) == len(m.queries)


def test_negated_motion():
    assert motion.parse("Organ trade should not be legalized").negated


def test_bm25_prefers_matching_doc():
    bm = retrieval.BM25(["preschool raises graduation rates", "the weather was cold", "preschool costs money"])
    s = bm.scores("preschool graduation")
    assert s.argmax() == 0 and s[1] == 0


def test_rrf_fuses_rankings():
    fused = retrieval.rrf([np.array([2, 0, 1]), np.array([2, 1, 0])])
    assert fused.argmax() == 2


def test_wiki_page_split_skips_reference_sections():
    text = "Intro sentence that is long enough to keep here. Another sentence that is also long enough to keep.\n== References ==\nA reference line that is long enough to count as a sentence here."
    ps = passages_from_page("Preschool", text)
    assert [p.section for p in ps] == ["", ""] and all("reference" not in p.text.lower() for p in ps)


def test_utf16_offsets_round_trip():
    text = "Fire 🔥 blocks sunlight for a decade."
    i = text.index("blocks")
    u = scythe.py_to_utf16(text, i)
    assert u == i + 1 and scythe.utf16_to_py(text, u) == i


def test_scythe_quote_and_read_text():
    card = {"id": 12, "text": "Alan Robock found that soot from burning cities would block sunlight.",
            "spans": [{"style": "highlight", "key": "sc", "start_char": 23, "end_char": 41}]}
    assert scythe.read_text(card) == "soot from burning"[:18].strip() or scythe.read_text(card).startswith("soot from burning")
    q = scythe.quote_sentence(card, "soot from burning cities")
    assert q.markdown() == "[“soot from burning cities”](/#/cards/12?words=23-47)"
    assert scythe.quote_sentence(card, "not in the card") is None


def test_clean_strips_citations_and_fragments():
    assert speech.clean("Answer: Preschool helps [3] children. It also helps fam") == "Preschool helps children."


def test_distinct3_flags_repetition():
    assert speech.distinct3("a b c a b c a b c a b c") < 0.5 < speech.distinct3("one two three four five six")


def test_prompt_kinds_differ_by_side():
    p = Position(0, "Preschool is too expensive for taxpayers.", [], 1.0, None)
    m = motion.parse("We should subsidize preschool")
    assert "cause this harm" in prompt_for("no_link", p, m, "pro")
    assert "deliver this benefit" in prompt_for("no_link", p, m, "con")
    assert "Facts:\n1. x" in prompt_for("evidence", p, m, "pro", "1. x")


def make_slot(sid, kind="answer", vec=None, **kw):
    v = vec if vec is not None else np.ones(384, dtype=np.float32) / np.sqrt(384)
    return Slot(id=sid, kind=kind, label=sid, target="t", vec=v, prompt="p", facts=[], side="pro", motion="m", **kw)


def test_best_prefers_passing_bloom_then_scythe():
    s = make_slot("a")
    s.drafts = [Draft(1, "a", 1, "x", "extractive", {"ok": True}, 0.7),
                Draft(2, "a", 2, "y", "bloom", {"ok": True}, 0.65),
                Draft(3, "a", 3, "z", "bloom", {"ok": False}, 0.95)]
    assert s.best.id == 2
    s.drafts.append(Draft(4, "a", 4, "w", "scythe", {"ok": True}, 0.5))
    assert s.best.id == 4


def test_priority_favours_salient_unimproved_slots():
    pool = DraftPool()
    hot, cold, spent = make_slot("hot"), make_slot("cold"), make_slot("spent")
    hot.salience, cold.salience, spent.salience = 1.0, 0.1, 1.0
    spent.spoken = True
    assert pool.priority(hot) > pool.priority(cold) > pool.priority(spent) == 0
    hot.attempts = 4
    assert pool.priority(hot) == 0          # gives other slots a turn


def test_probe_ranks_matching_answer_first(monkeypatch):
    from debater import drafts
    a, b = np.zeros(384, dtype=np.float32), np.zeros(384, dtype=np.float32)
    a[0], b[1] = 1, 1
    monkeypatch.setattr(drafts, "embed", lambda texts: np.stack([a for _ in texts]))
    pool = DraftPool()
    pool.slots = {"x": make_slot("x", vec=a), "y": make_slot("y", vec=b)}
    ranked = pool.probe("They say preschool is too expensive for families.")
    assert [s.id for s in ranked] == ["x", "y"]
    pool.mark_spoken(pool.slots["x"], "said")
    assert pool.probe("They say preschool is too expensive for families.")[0].id == "y"


def test_graph_extracts_effects_and_concepts():
    from debater.graph import extract
    g = extract([arg("Universal preschool increases high school graduation rates and reduces crime."),
                 arg("Subsidies do not reduce costs for families.")])
    assert "graduation rate" in " ".join(g.concepts) or any("graduation" in c for c in g.concepts)
    signs = {(e.effect.split()[-1], e.sign) for e in g.effects}
    assert ("rate", 1) in signs
    assert any(e.sign == 1 and "cost" in e.effect for e in g.effects if e.claim == 1)   # negation flips "reduce"


@pytest.mark.parametrize("file,block,side", [
    ("Aff – Preschool", None, "pro"), ("Neg: Cost DA", "Uniqueness", "con"), ("affirmative case", None, "pro"),
    ("Pro", None, "pro"), ("Con", None, "con"), ("Research", "Neg answers", "con"), ("Research", None, None),
    ("Negotiation theory", None, None),
])
def test_card_side_from_file_or_block(file, block, side):
    assert scythe.filed_side({"file": file, "block": block}) == side


def test_card_passage_carries_tag_and_side():
    p = scythe.card_passage({"id": 3, "tag": "Preschool pays for itself", "cite": "Heckman 21", "file": "Aff",
                             "text": "Every dollar returns seven.", "spans": [], "topic": {"resolution": "R"}})
    assert p.kind == "card" and p.meta == {"card_id": 3, "tag": "Preschool pays for itself", "side": "pro", "resolution": "R"}


def test_scythe_client_reads_cards_and_frontlines():
    import httpx
    cards = {7: {"id": 7, "tag": "Preschool raises earnings", "cite": "Heckman 21", "file": "Aff", "block": "Solvency",
                 "text": "Children in the program earned more as adults.", "spans": [], "topic": None},
             8: {"id": 8, "tag": "Fade-out", "cite": "Durkin 22", "file": "Neg", "block": None,
                 "text": "Gains faded by third grade.", "spans": [], "topic": None}}

    def handler(req: httpx.Request):
        assert req.headers["authorization"] == "Bearer t0k"
        if req.url.path == "/api/search":
            return httpx.Response(200, json={"scope": "cards", "total": 2, "results": [{"id": 7}, {"id": 8}]})
        if req.url.path.startswith("/api/cards/") and req.url.path.endswith("/backlinks"):
            return httpx.Response(200, json=[{"id": 8, "relation": "answers"}, {"id": 9, "relation": "supports"}])
        if req.url.path.startswith("/api/cards/"):
            return httpx.Response(200, json=cards[int(req.url.path.rsplit("/", 1)[1])])
        return httpx.Response(404)

    sc = scythe.Scythe("http://team.test", "t0k", httpx.Client(base_url="http://team.test", transport=httpx.MockTransport(handler),
                                                               headers={"Authorization": "Bearer t0k"}))
    ps = sc.passages(["preschool"])
    assert [(p.meta["card_id"], p.meta["side"]) for p in ps] == [(7, "pro"), (8, "con")]
    assert [b["id"] for b in sc.answers_to(7)] == [8]


def test_clean_strips_inline_list_numbers():
    assert speech.clean("6) One thing. 7) Two things. 10) Done.") == "One thing. Two things. Done."


def test_failed_draft_is_never_best():
    s = Slot(id="x", kind="answer", label="", target="", vec=None, prompt="", facts=[], side="pro", motion="m")
    s.drafts = [Draft(1, "x", 1, "bad", "bloom", {"ok": False}, 0.9)]
    assert s.best is None


def test_cards_count_as_evidence():
    assert "card" in speech.EVIDENCE_KINDS and "lead" not in speech.EVIDENCE_KINDS


def test_filed_side_ignored_for_another_resolution(monkeypatch):
    from debater import mining
    from debater.corpus import Passage
    monkeypatch.setattr(mining, "embed", lambda xs: np.array([[1.0, 0.0], [0.0, 1.0]]))
    p = Passage("c", "t", "t", "T", "", "", "card", {"side": "pro", "resolution": "Nuclear power"})
    assert mining.filed_for(p, "We should subsidize preschool") is None
    p.meta["resolution"] = None
    assert mining.filed_for(p, "We should subsidize preschool") == "pro"


@pytest.mark.parametrize("claim,expected", [
    ("We should subsidize preschool because it provides many benefits for children.", "preschool provides many benefits for children"),
    ("We should subsidize preschool because they raise earnings; taxes rise too", "preschool programs raise earnings"),
    ("Taxes would go up", "Taxes would go up"),
])
def test_heading_is_the_reason(claim, expected):
    assert speech.heading(claim, "preschool") == expected


@pytest.mark.parametrize("text,ok", [
    ("Preschool boosts reading scores for low-income children.", True),
    ("At age 19, 67% graduated, compared to only 49% of the control group.", True),
    ("The McMartin Preschool closed, and the building was ultimately demolished.", False),
    ("In 1983 a mother reported to the police that her son had been abused.", False),
    ("Preschool education is the provision of structured learning before formal education.", False),
    ("These programs improve outcomes.", False),                       # can't be quoted on its own
])
def test_evidence_must_state_an_effect_and_stand_alone(text, ok):
    from debater.mining import citable
    assert citable(arg(text)) is ok
    assert citable(arg(text, kind="card")) and not citable(arg(text, kind="lead"))


def test_clean_drops_headings_and_unfinished_sentences():
    assert speech.clean("Title: Why it matters Introduction: Preschool helps. Conclusion: Fund it.") == "Preschool helps. Fund it."
    assert speech.clean("It helps children. It builds self-control, self-") == "It helps children."


def test_rebuttal_answers_each_position_once(monkeypatch):
    from debater import drafts, head
    v = np.zeros(384, dtype=np.float32); v[0] = 1
    monkeypatch.setattr(drafts, "embed", lambda texts: np.stack([v for _ in texts]))
    monkeypatch.setattr(head, "consistent", lambda pool, text: True)
    pool = DraftPool()
    for kind in ("evidence", "outweighs"):
        s = make_slot(kind, vec=v, position=0, answer_kind=kind)
        s.drafts = [Draft(1, kind, 1, kind, "bloom", {"ok": True}, 0.9)]
        pool.slots[kind] = s
    picked, match, position = head.answers_for(pool, "They say preschool harms children.")
    assert [s.id for s, _ in picked] == ["evidence", "outweighs"] and position == 0
    pool.mark_spoken(pool.slots["evidence"], "said")
    assert head.answers_for(pool, "They say preschool harms children.")[0] == []


def test_evidence_must_say_the_subject_is_good_or_bad():
    from debater.mining import citable
    a = arg("The fiscal year 2007 budget had an initial $45 million increase for preschool slots.")
    a.impact = 0.02
    assert not citable(a)


def test_editor_cuts_a_sentence_that_reverses_its_source(monkeypatch):
    monkeypatch.setattr(speech, "stance", lambda sents, m: np.array([[0.0, 1.0, 0.0]] * len(sents)))
    monkeypatch.setattr(speech, "embed", lambda xs: np.ones((len(xs), 384), dtype=np.float32) / np.sqrt(384))
    monkeypatch.setattr(speech, "contradicts", lambda src, sents: np.array([0.99 if "better" in s else 0.0 for s in sents]))
    fact = arg("A study found the program is less effective than preschool.")
    text, cut = speech.edit("The program is less effective than preschool. The program is better than preschool.", [fact], "m", "pro")
    assert text == "The program is less effective than preschool."
    assert "contradicts its source" in cut[0]["why"]


def test_editor_cuts_a_sentence_that_blends_two_sources(monkeypatch):
    monkeypatch.setattr(speech, "stance", lambda sents, m: np.array([[0.0, 1.0, 0.0]] * len(sents)))
    monkeypatch.setattr(speech, "embed", lambda xs: np.ones((len(xs), 384), dtype=np.float32) / np.sqrt(384))
    monkeypatch.setattr(speech, "contradicts", lambda src, sents: np.zeros(len(sents)))
    facts = [arg("The Perry Preschool Project raised adult earnings."), arg("Programs in North Carolina returned 7 dollars.")]
    text, cut = speech.edit("The Perry Preschool Project in North Carolina raised earnings. The Perry Preschool Project raised earnings.",
                            facts, "We should subsidize preschool", "pro")
    assert text == "The Perry Preschool Project raised earnings." and cut[0]["why"] == "blends two sources"


def test_drop_lead():
    assert speech.drop_lead("Secondly, the report shows gains.") == "The report shows gains."
    assert speech.drop_lead("3 because it helps") == "Because it helps"


def test_themes_use_only_the_strongest_evidence():
    rng = np.random.default_rng(0)
    pool = []
    for i in range(30):
        v = rng.normal(size=384).astype(np.float32)
        pool.append(arg(f"s{i}", pro=0.9 - i * 0.01, vec=v / np.linalg.norm(v)))
    pool.append(arg("lead", kind="lead"))
    used = {a.p.text for g in speech.themes(pool, "pro", k=3) for a in g}
    assert used and used <= {f"s{i}" for i in range(15)}


def test_unready_frontline_is_not_called_answered(monkeypatch):
    from debater import drafts, head
    v = np.zeros(384, dtype=np.float32); v[0] = 1
    monkeypatch.setattr(drafts, "embed", lambda texts: np.stack([v for _ in texts]))
    pool = DraftPool()
    pool.slots = {"o": make_slot("o", vec=v, position=3, answer_kind="outweighs")}
    assert head.answers_for(pool, "They say the home matters more.")[2] is None        # so it gets a live answer


def test_drafter_serves_the_speech_that_is_waiting():
    pool = DraftPool()
    pool.slots = {"c": make_slot("c", kind="case"), "a": make_slot("a")}
    pool.slots["c"].salience, pool.slots["a"].salience = 0.1, 1.0
    order = []
    def fake(slot):
        order.append(slot.id); slot.attempts += 1
    pool.draft_once = fake
    pool.step()                                  # nobody waiting: the most salient first
    pool.focus = (("case",), 1)
    pool.step(); pool.step()                     # an opening is waiting on the case, then back to normal
    assert order == ["a", "c", "a"]
