"""Fine-tune the two small argument models that stand in for Project Debater's
BERT stance and argument-quality services. Splits are IBM's own, which keep test
topics disjoint from training topics.

  stance : (argument, motion) -> contradiction / entailment / neutral
           "neutral" examples are arguments paired with an unrelated motion, so
           the model also learns to reject off-topic sentences.
  quality: (argument, motion) -> 0..1, IBM's weighted-average crowd quality.
"""
import csv, json, random, sys, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
IBM, OUT = ROOT / "data/ibm", ROOT / "models"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
CON, PRO, NEU = 0, 1, 2          # label order of cross-encoder/nli-deberta-v3-*
random.seed(0); np.random.seed(0); torch.manual_seed(0)


def argq(split):
    return list(csv.DictReader(open(IBM / f"argq_{split}.csv", encoding="utf-8")))


def stance_rows(split):
    rows = argq(split)
    out = [(r["argument"], r["topic"], PRO if r["stance_WA"] == "1" else CON)
           for r in rows if r["stance_WA"] in ("1", "-1")]
    topics = sorted({r["topic"] for r in rows})
    for r in random.sample(rows, len(rows) // 3):
        out.append((r["argument"], random.choice([t for t in topics if t != r["topic"]]), NEU))
    return out


def claim_rows(split):
    return [(r["claims.claimCorrectedText"], r["topicText"], PRO if r["claims.stance"] == "PRO" else CON)
            for r in csv.DictReader(open(IBM / f"stance_{split}.csv", encoding="utf-8"))]


def batches(tok, rows, bs, shuffle):
    def col(b):
        x = tok([r[0] for r in b], [r[1] for r in b], truncation=True, max_length=96,
                padding=True, return_tensors="pt")
        return x, torch.tensor([r[2] for r in b])
    return DataLoader(rows, batch_size=bs, shuffle=shuffle, collate_fn=col)


@torch.no_grad()
def predict(model, tok, rows):
    model.eval()
    return np.concatenate([model(**x.to(DEV)).logits.float().cpu().numpy() for x, _ in batches(tok, rows, 64, False)])


def fit(model, tok, rows, loss_fn, lr, epochs, bs=32):
    dl = batches(tok, rows, bs, True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(dl) * epochs
    sch = get_linear_schedule_with_warmup(opt, total // 10, total)
    t, step = time.time(), 0
    for _ in range(epochs):
        model.train()
        for x, y in dl:
            loss = loss_fn(model(**x.to(DEV)).logits, y.to(DEV))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(); step += 1
            if step % 100 == 0:
                print(f"  {step}/{total} loss {loss.item():.3f} {time.time()-t:.0f}s", flush=True)


def stance_scores(logits, rows):
    y = np.array([r[2] for r in rows])
    m = y != NEU
    return {"accuracy_3way": float((logits.argmax(1) == y).mean()),
            "accuracy_pro_con": float(((logits[m, PRO] > logits[m, CON]) == (y[m] == PRO)).mean()),
            "n": len(rows)}


def train_stance():
    name = "cross-encoder/nli-deberta-v3-base"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, use_safetensors=True).float().to(DEV)
    ta, tc = stance_rows("test"), claim_rows("test")
    res = {"zero_shot": {"args30k": stance_scores(predict(model, tok, ta), ta),
                         "wiki_claims": stance_scores(predict(model, tok, tc), tc)}}
    print(json.dumps(res), flush=True)
    fit(model, tok, stance_rows("train") + claim_rows("train") * 2, torch.nn.functional.cross_entropy, 2e-5, 1, bs=16)
    res["fine_tuned"] = {"args30k": stance_scores(predict(model, tok, ta), ta),
                         "wiki_claims": stance_scores(predict(model, tok, tc), tc)}
    model.save_pretrained(OUT / "stance"); tok.save_pretrained(OUT / "stance")
    return res


def train_quality():
    from scipy.stats import pearsonr, spearmanr
    name = "cross-encoder/ms-marco-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, use_safetensors=True).float().to(DEV)
    rows = {s: [(r["argument"], r["topic"], float(r["WA"])) for r in argq(s)] for s in ("train", "test")}
    fit(model, tok, rows["train"],
        lambda z, y: torch.nn.functional.binary_cross_entropy_with_logits(z.squeeze(-1), y.float()), 3e-5, 3)
    p, y = predict(model, tok, rows["test"]).squeeze(-1), [r[2] for r in rows["test"]]
    model.save_pretrained(OUT / "quality"); tok.save_pretrained(OUT / "quality")
    return {"pearson": float(pearsonr(p, y)[0]), "spearman": float(spearmanr(p, y)[0]), "n": len(y)}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    path = OUT / "scorer_metrics.json"
    m = json.loads(path.read_text()) if path.exists() else {}
    for what in sys.argv[1:] or ["quality", "stance"]:
        m[what] = train_quality() if what == "quality" else train_stance()
        print(what, json.dumps(m[what], indent=1), flush=True)
        path.write_text(json.dumps(m, indent=1))
