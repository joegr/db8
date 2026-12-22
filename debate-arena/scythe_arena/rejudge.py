"""Ask the computer judge again, and compare.

    python -m scythe_arena.rejudge debate.json

It puts the debate to the model just as the arena did: the same words, settings and seed, all worked out from the record.
It needs Ollama with the same model. A model just loaded can answer in other words than one already in memory, though each
is steady, so it asks both ways before it says the answer differs. The same answer is strong evidence that the ballot is the model's own. A different one
isn't proof of cheating: another version of Ollama, or another kind of computer, can round differently and answer otherwise.
"""
import json
import sys

from . import cards as C
from . import computer, rules
from .verify import check_record


def rejudge(record: dict) -> tuple[bool, str]:
    st = check_record(record)
    run = (st["ballot"] or {}).get("run")
    rules.need(run, "this record has no computer judge's working in it")
    rules.need(run["form"] == computer.FORM, "another version of the arena judged this debate, and asked in other words")
    computer.MODEL = run["model"]
    here, before = computer.runs_on(), rules.debate(record["events"][:-1])
    prompt, told = computer.judge_prompt(before, {c["id"]: c for c in record["cards"]}), []
    if run["digest"] and here["digest"] and here["digest"] != run["digest"]:
        told.append("The model here isn't the same build as the arena's.")
    if here["ollama"] != run["ollama"]:
        told.append(f"Ollama here is {here['ollama'] or 'unknown'}; the arena's was {run['ollama'] or 'unknown'}.")
    for n in range(run["try"] + 1):
        answer = computer.put(prompt, {**run["options"], "seed": rules.judge_seed(before["head"], n)})
        if n < run["try"] and rules.ballot_from(answer):
            return False, " ".join(["DIFFERENT: the arena says an earlier try gave no ballot, but here it gave one.", *told])
    if answer != run["answer"]:
        computer.unload()
        fresh = computer.put(prompt, run["options"])
        answer = fresh if fresh == run["answer"] else answer
    if answer == run["answer"]:
        return True, " ".join(["THE SAME: the judge gave this answer again, word for word.", *told])
    ballot = rules.ballot_from(answer)
    same = ballot and ballot["winner"] == st["winner"]
    return False, " ".join([f"DIFFERENT words, {'the same winner' if same else 'and another winner' if ballot else 'and no clear ballot'}. That alone doesn't show the ballot was made up.", *told])


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    with open(sys.argv[1], encoding="utf-8") as f:
        record = json.load(f)
    try:
        same, said = rejudge(record)
    except (rules.Broken, C.BadCard, computer.NoAnswer, KeyError, TypeError, ValueError) as x:
        print(f"Can't compare: {x}")
        return 2
    print(said)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
