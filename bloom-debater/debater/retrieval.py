"""Hybrid retrieval: BM25 and dense embeddings, fused with reciprocal rank fusion (RRF)."""
from __future__ import annotations
import math, re
from collections import Counter
from functools import lru_cache
import numpy as np
from . import config

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to in and or for on is are was were be been by with as at that this it its from which "
           "has have had not but also their they he she his her than such these those can may will would".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.toks = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        df = Counter(t for d in self.toks for t in set(d))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.toks]

    def scores(self, query: str) -> np.ndarray:
        q = set(tokenize(query))
        out = np.zeros(len(self.toks))
        for i, (tf, d) in enumerate(zip(self.tf, self.toks)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avg)
            out[i] = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return out


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


def embed(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    return embedder().encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """rankings: arrays of document indices, best first. Returns fused scores per document."""
    n = max((r.max() for r in rankings if len(r)), default=-1) + 1
    out = np.zeros(n)
    for r in rankings:
        out[r] += 1.0 / (k + np.arange(1, len(r) + 1))
    return out


def hybrid(queries: list[str], docs: list[str], doc_vecs: np.ndarray, top: int, depth: int = 200):
    """Indices and fused scores of the `top` best docs over all queries."""
    if not docs:
        return np.array([], dtype=int), np.array([])
    bm = BM25(docs)
    qv = embed(queries)
    ranks = []
    for q, v in zip(queries, qv):
        ranks.append(np.argsort(-bm.scores(q))[:depth])
        ranks.append(np.argsort(-(doc_vecs @ v))[:depth])
    fused = rrf(ranks)
    fused = np.pad(fused, (0, len(docs) - len(fused)))
    idx = np.argsort(-fused)[:top]
    return idx, fused[idx]
