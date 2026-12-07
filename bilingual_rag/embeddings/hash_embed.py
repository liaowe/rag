"""Offline feature-hashing embeddings for Chinese + English.

This is the zero-setup fallback: no model download, no API key, deterministic
across machines.  It works on *lexical* overlap, so it shines for keyword-like
questions and exact terminology (which is a large share of document Q&A), while
it cannot bridge synonyms the way a trained model does.  Switch
``BRAG_EMBED_PROVIDER`` to ``api`` or ``local`` for semantic retrieval.

Features
--------
Chinese : character unigrams (weight 1.0) + bigrams (weight 1.4)
English : lower-cased word unigrams (1.0) + adjacent word bigrams (0.6)
Both    : sub-linear term frequency, signed hashing into ``dim`` buckets, L2 norm
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence

from langchain_core.embeddings import Embeddings

from bilingual_rag.text_utils import (
    EN_STOPWORDS,
    ZH_STOPWORDS,
    _CJK_RE,
    _split_runs,
    stable_hash,
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*")


class HashEmbeddings(Embeddings):
    """Deterministic, dependency-free bilingual embedding function."""

    def __init__(self, dim: int = 1024, normalize: bool = True) -> None:
        if dim < 64:
            raise ValueError("dim must be >= 64")
        self.dim = dim
        self.normalize = normalize

    # ------------------------------------------------------------ interface
    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"HashEmbeddings(dim={self.dim})"

    # -------------------------------------------------------------- internals
    def _features(self, text: str) -> Dict[str, float]:
        feats: Dict[str, float] = {}
        if not text:
            return feats
        text = text.lower()
        for run in _split_runs(text):
            if _CJK_RE.search(run):
                chars = [c for c in run if _CJK_RE.match(c)]
                for char in chars:
                    if char in ZH_STOPWORDS:
                        continue
                    feats[f"z1:{char}"] = feats.get(f"z1:{char}", 0.0) + 1.0
                for i in range(len(chars) - 1):
                    gram = chars[i] + chars[i + 1]
                    feats[f"z2:{gram}"] = feats.get(f"z2:{gram}", 0.0) + 1.4
            else:
                words = [
                    w for w in _WORD_RE.findall(run)
                    if w not in EN_STOPWORDS and len(w) > 1
                ]
                for word in words:
                    feats[f"w1:{word}"] = feats.get(f"w1:{word}", 0.0) + 1.0
                for a, b in zip(words, words[1:]):
                    feats[f"w2:{a}_{b}"] = feats.get(f"w2:{a}_{b}", 0.0) + 0.6
        return feats

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        for feature, count in self._features(text).items():
            bucket = stable_hash(feature, self.dim * 2)
            index = bucket % self.dim
            sign = 1.0 if bucket < self.dim else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        if self.normalize:
            norm = math.sqrt(sum(v * v for v in vector))
            if norm > 0:
                vector = [v / norm for v in vector]
        return vector
