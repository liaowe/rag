"""A small, dependency-free BM25 index for bilingual text.

Chroma gives us semantic recall; BM25 gives us exact terminology recall
(product codes, names, "LLaMA 2 70B", ...).  Chinese tokenisation comes from
jieba (search mode), English from a simple word regex.

The index is built from the chunks already stored in Chroma and cached on disk,
so restarting the process does not re-tokenise the whole corpus.

BM25 索引与搜索（jieba `cut_for_search` 分词），gzip 缓存

5、检索编排：BM25
"""

from __future__ import annotations

import gzip
import math
import pickle
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

from bilingual_rag.logging_utils import get_logger
from bilingual_rag.text_utils import tokenize

logger = get_logger("retrieval.bm25")

CACHE_VERSION = 3


@dataclass
class BM25Hit:
    document: Document
    score: float


class BM25Index:
    """Okapi BM25 with jieba-aware tokenisation."""

    def __init__(
        self,
        documents: Sequence[Document],
        k1: float = 1.5,
        b: float = 0.75,
        tokens: Optional[Sequence[Sequence[str]]] = None,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.documents: List[Document] = list(documents)
        # Tokenisation is the expensive part for large corpora: callers (the disk
        # cache) can pass pre-computed tokens to skip it.
        self.tokens: List[List[str]] = (
            [list(item) for item in tokens] if tokens is not None
            else [tokenize(d.page_content) for d in self.documents]
        )
        self.term_freqs: List[Counter] = [Counter(t) for t in self.tokens]
        self.lengths: List[int] = [len(t) for t in self.tokens]
        self.avg_length: float = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        self.doc_freq: Counter = Counter()
        for freqs in self.term_freqs:
            self.doc_freq.update(freqs.keys())
        self.total_docs = len(self.documents)
        self._idf: Dict[str, float] = {}

    # ------------------------------------------------------------------ idf
    def idf(self, term: str) -> float:
        cached = self._idf.get(term)
        if cached is not None:
            return cached
        df = self.doc_freq.get(term, 0)
        # BM25+ style smoothed idf, always positive.
        value = math.log(1.0 + (self.total_docs - df + 0.5) / (df + 0.5))
        self._idf[term] = value
        return value

    # --------------------------------------------------------------- search
    def search(
        self,
        query: str,
        k: int = 30,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[BM25Hit]:
        if not self.documents or not query.strip():
            return []
        query_terms = tokenize(query)
        if not query_terms:
            return []
        unique_terms = list(dict.fromkeys(query_terms))
        scores: List[Tuple[int, float]] = []
        avg = self.avg_length or 1.0
        for index, freqs in enumerate(self.term_freqs):
            if where and not _matches(self.documents[index].metadata, where):
                continue
            length = self.lengths[index] or 1
            score = 0.0
            for term in unique_terms:
                tf = freqs.get(term)
                if not tf:
                    continue
                denominator = tf + self.k1 * (1 - self.b + self.b * length / avg)
                score += self.idf(term) * tf * (self.k1 + 1) / denominator
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return [BM25Hit(self.documents[i], float(s)) for i, s in scores[:k]]

    def __len__(self) -> int:
        return len(self.documents)


# --------------------------------------------------------------------------- #
# Metadata filtering
# --------------------------------------------------------------------------- #
def _matches(metadata: Dict[str, Any], where: Dict[str, Any]) -> bool:
    from bilingual_rag.filters import matches_where

    return matches_where(metadata, where)


# --------------------------------------------------------------------------- #
# Disk cache
# --------------------------------------------------------------------------- #
class BM25Cache:
    """Persist the tokenised corpus so restarts are instant.

    Texts, metadata and the *tokens themselves* are stored (gzip-compressed):
    re-tokenising tens of thousands of chunks with jieba takes minutes on a slow
    CPU, which used to defeat the purpose of the cache.
    """

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = Path(cache_path)

    def load(self, signature: str) -> Optional[BM25Index]:
        if not self.cache_path.exists():
            return None
        try:
            with gzip.open(self.cache_path, "rb") as handle:
                payload = pickle.load(handle)
        except Exception as exc:  # corrupt / old cache must never break the app
            logger.warning("ignoring unreadable BM25 cache (%s)", exc)
            return None
        if payload.get("version") != CACHE_VERSION or payload.get("signature") != signature:
            logger.debug("BM25 cache signature mismatch, rebuilding")
            return None
        documents = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(payload["texts"], payload["metadatas"])
        ]
        tokens = [token_str.split("\x1f") if token_str else [] for token_str in payload["tokens"]]
        index = BM25Index(documents, tokens=tokens)
        logger.info("loaded BM25 cache with %d chunks", len(documents))
        return index

    def save(self, signature: str, index: BM25Index) -> None:
        payload = {
            "version": CACHE_VERSION,
            "signature": signature,
            "created_at": time.time(),
            "texts": [d.page_content for d in index.documents],
            "metadatas": [d.metadata for d in index.documents],
            "tokens": ["\x1f".join(tokens) for tokens in index.tokens],
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        try:
            with gzip.open(tmp, "wb", compresslevel=3) as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(self.cache_path)
        except Exception as exc:  # pragma: no cover - disk issues
            logger.warning("could not write BM25 cache: %s", exc)

    def clear(self) -> None:
        try:
            self.cache_path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover
            pass
