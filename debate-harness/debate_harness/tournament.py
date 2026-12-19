"""Every model meets every other, once on each side."""
from __future__ import annotations
import dataclasses, hashlib, itertools, json
from pathlib import Path
from typing import Any, Callable
from . import prompts
from .formats import FORMATS, Format
from .graph import Debate
from .models import label
from .output import save, slug, verdict


def tournament(models: list, motions: list[str], judges: list, format: str | Format = "standard", evidence: str = "",
               out: Path | None = None, log: Callable = print, **debate_options: Any) -> dict:
    """Each model fills every seat of its team. With `out`, finished debates are kept there and not run again,
    so an interrupted tournament resumes."""
    names = [label(m) for m in models]
    if len(set(names)) < max(2, len(names)):
        raise ValueError(f"A tournament needs at least two models with different names, not {names}")
    if not judges:
        raise ValueError("A tournament needs at least one judge")
    fmt = FORMATS[format] if isinstance(format, str) else format
    games = [(mo, a, b) for mo in motions for a, b in itertools.permutations(models, 2)]
    results = []
    for k, (motion, pro, con) in enumerate(games, 1):
        d = Debate(pro, con, judges, fmt, **debate_options)
        key = json.dumps([motion, d.labels, d.judge_labels, dataclasses.asdict(fmt), d.first, evidence, sorted(d.cards),
                          str(prompts.DEBATER), str(prompts.JUDGE), prompts.SPEAK, prompts.ASK, prompts.ANSWER, prompts.NOTE],
                         sort_keys=True, default=str)
        path = Path(out) / f"{slug(motion)}-{hashlib.sha256(key.encode()).hexdigest()[:10]}.json" if out else None
        head = f"[{k}/{len(games)}] {motion} | PRO {d.team_label['pro']} | CON {d.team_label['con']}"
        if path and path.exists():
            r = json.loads(path.read_text())
            log(f"{head}: already done, {verdict(r)}")
        else:
            r = d.invoke({"motion": motion, "evidence": evidence})
            log(f"{head}: {verdict(r)}")
            if path and not r["error"] and all(b.get("winner") for b in r["ballots"]):     # otherwise try again next time
                save(r, path)
        results.append(r)
    return {"standings": standings(results, names), "debates": results}


def standings(results: list[dict], names: list[str]) -> list[dict]:
    rows = {n: {"model": n, "won": 0, "lost": 0, "won_as_pro": 0, "won_as_con": 0, "undecided": 0} for n in names}
    for r in results:
        for side in ("pro", "con"):
            row = rows[r[side]]
            if not r["winner"]:
                row["undecided"] += 1
            elif r["winner"] == side:
                row["won"] += 1
                row[f"won_as_{side}"] += 1
            else:
                row["lost"] += 1
    return sorted(rows.values(), key=lambda x: (-x["won"], x["lost"]))
