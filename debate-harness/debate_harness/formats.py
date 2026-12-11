"""Debate formats as data. A format is a list of segments in speaking order. Teams are A (speaks first)
and B; which of PRO and CON is A is fixed, except in formats where a coin toss decides it (Public Forum)."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Speech:
    team: str           # "A" or "B"
    speaker: int        # 1 or 2
    name: str
    words: int
    task: str


@dataclass(frozen=True)
class Crossfire:
    """Questions and answers between seats. The first seat's team asks first; teams take turns asking,
    unless one_way (cross-examination), when only the first seat's team asks."""
    name: str
    seats: tuple[tuple[str, int], ...]
    exchanges: int
    one_way: bool = False
    question_words: int = 50
    answer_words: int = 90

    def turns(self) -> list[tuple[tuple[str, int], tuple[str, int]]]:
        """(asker, answerer) for each exchange."""
        first = [s for s in self.seats if s[0] == self.seats[0][0]]
        second = [s for s in self.seats if s[0] != self.seats[0][0]]
        out = []
        for q in range(self.exchanges):
            n = q if self.one_way else q // 2
            ask, answer = (first, second) if self.one_way or q % 2 == 0 else (second, first)
            out.append((ask[n % len(ask)], answer[n % len(answer)]))
        return out


@dataclass(frozen=True)
class Huddle:
    """A teammate passes a private note to the partner who speaks next. The other team and the judges never see it."""
    team: str
    speaker: int        # who writes the note
    before: str         # the speech it prepares
    words: int = 80


@dataclass(frozen=True)
class Format:
    name: str
    title: str
    team_size: int
    segments: tuple
    coin_toss: bool = False     # True: either side may speak first

    def seats(self) -> list[tuple[str, int]]:
        return [(t, n) for t in "AB" for n in range(1, self.team_size + 1)]


OPEN = "Give your side's case: two or three distinct arguments, each with a reason and why it matters."
REBUT = "Answer the other side's strongest arguments. For each, say what they claimed and why it is wrong or outweighed. Then defend your own case."
CLOSE = "Explain why your side has won: weigh the main points of disagreement. Make no new arguments."

CONSTRUCTIVE = "Present your team's case: one or two contentions, each with a claim, the reasoning behind it, and its impact."
PF_REBUTTAL = ("Attack the other team's contentions: for each, say what they claimed and why it is wrong or outweighed. "
               "If your own case has already been attacked, answer those attacks too.")
SUMMARY = ("Choose the issues that matter most. Extend your team's strongest argument, answer the attacks on it, "
           "and begin weighing it against theirs. Make no new arguments.")
FINAL_FOCUS = ("Tell the judge why your team won: weigh your one or two best arguments against theirs. "
               "Use only what your team said in summary. Make no new arguments.")

A, B = "A", "B"

FORMATS = {f.name: f for f in [
    Format("quick", "short", 1, (Speech(A, 1, "opening", 200, OPEN), Speech(B, 1, "opening", 200, OPEN),
                                 Speech(A, 1, "rebuttal", 200, REBUT), Speech(B, 1, "rebuttal", 200, REBUT))),
    Format("standard", "two-speech", 1, (Speech(A, 1, "opening", 350, OPEN), Speech(B, 1, "opening", 350, OPEN),
                                         Speech(A, 1, "rebuttal", 300, REBUT), Speech(B, 1, "rebuttal", 300, REBUT),
                                         Speech(B, 1, "closing", 150, CLOSE), Speech(A, 1, "closing", 150, CLOSE))),
    Format("ld", "Lincoln-Douglas", 1, (
        Speech(A, 1, "constructive", 400, OPEN),
        Crossfire("cross-examination", ((B, 1), (A, 1)), 3, one_way=True),
        Speech(B, 1, "constructive and rebuttal", 450, OPEN + " Then: " + REBUT),
        Crossfire("cross-examination", ((A, 1), (B, 1)), 3, one_way=True),
        Speech(A, 1, "first rebuttal", 250, REBUT),
        Speech(B, 1, "closing rebuttal", 350, REBUT + " " + CLOSE),
        Speech(A, 1, "closing rebuttal", 200, REBUT + " " + CLOSE))),
    # Public Forum: two speakers a side. Times are NSDA's, at ~150 words a minute; prep time becomes partner notes.
    Format("pf", "Public Forum", 2, (
        Speech(A, 1, "constructive", 600, CONSTRUCTIVE),
        Speech(B, 1, "constructive", 600, CONSTRUCTIVE),
        Crossfire("first crossfire", ((A, 1), (B, 1)), 4),
        Speech(A, 2, "rebuttal", 600, PF_REBUTTAL),
        Speech(B, 2, "rebuttal", 600, PF_REBUTTAL),
        Crossfire("second crossfire", ((A, 2), (B, 2)), 4),
        Huddle(A, 2, "summary"),
        Speech(A, 1, "summary", 450, SUMMARY),
        Huddle(B, 2, "summary"),
        Speech(B, 1, "summary", 450, SUMMARY),
        Crossfire("grand crossfire", ((A, 1), (B, 1), (A, 2), (B, 2)), 4),
        Huddle(A, 1, "final focus"),
        Speech(A, 2, "final focus", 300, FINAL_FOCUS),
        Huddle(B, 1, "final focus"),
        Speech(B, 2, "final focus", 300, FINAL_FOCUS)), coin_toss=True),
]}
