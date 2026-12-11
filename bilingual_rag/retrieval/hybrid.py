"""Hybrid retrieval: dense (Chroma) + sparse (BM25) + RRF fusion + MMR.

Why hybrid?  A bilingual corpus mixes precise terminology ("LLaMA 2", "70B",
"健康档案") with long paraphrased explanations.  Dense retrieval handles the
paraphrases, BM25 handles the exact terms, and reciprocal-rank fusion combines
both without having to calibrate unrelated score scales.

Extras on top of the fused ranking:

* language boost – a Chinese question prefers Chinese chunks (and vice versa),
  which matters when the same fact appears in both languages
* MMR – keeps the retrieved context diverse instead of five near-duplicate chunks
* neighbour expansion – pulls in the chunks around each hit so answers do not
  start mid-sentence
  
混合检索：稠密向量 + BM25，RRF 融合、语种加权、MMR、邻居扩展

5、检索编排：融合/MMR
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from bilingual_rag.logging_utils import get_logger
from bilingual_rag.retrieval.bm25 import BM25Index
from bilingual_rag.store import ChromaStore
from bilingual_rag.text_utils import detect_language

logger = get_logger("retrieval.hybrid")


@dataclass
class ScoredChunk:
    document: Document
    score: float = 0.0
    vector_score: float = 0.0
    bm25_score: float = 0.0
    vector_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    neighbor: bool = False

    # ------------------------------------------------------------- accessors
    @property
    def text(self) -> str:
        return self.document.page_content

    @property
    def metadata(self) -> Dict[str, Any]:
        return self.document.metadata

    @property
    def chunk_id(self) -> str:
        return str(self.metadata.get("chunk_id", ""))

    def as_dict(self) -> Dict[str, Any]:
        meta = self.metadata
        return {
            "chunk_id": self.chunk_id,
            "source": meta.get("source", ""),
            "page": meta.get("page", 0),
            "section": meta.get("section", ""),
            "lang": meta.get("lang", ""),
            "score": round(float(self.score), 6),
            "vector_score": round(float(self.vector_score), 6),
            "bm25_score": round(float(self.bm25_score), 4),
            "neighbor": self.neighbor,
            "text": self.text,
        }


class HybridRetriever:
    """Combines vector similarity with BM25 over the same Chroma corpus."""

    def __init__(
        self,
        store: ChromaStore,
        bm25: Optional[BM25Index] = None,
        *,
        top_k: int = 5,
        candidate_k: int = 30,
        alpha: float = 0.6,
        fusion: str = "rrf",
        rrf_k: int = 60,
        use_bm25: bool = True,
        use_mmr: bool = True,
        mmr_lambda: float = 0.7,
        lang_boost: float = 0.15,
        neighbor_window: int = 1,
    ) -> None:
        self.store = store
        self.bm25 = bm25
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.alpha = alpha
        self.fusion = fusion
        self.rrf_k = rrf_k
        self.use_bm25 = use_bm25
        self.use_mmr = use_mmr
        self.mmr_lambda = mmr_lambda
        self.lang_boost = lang_boost
        self.neighbor_window = neighbor_window

    # --------------------------------------------------------------- public
    def attach_bm25(self, bm25: Optional[BM25Index]) -> None:
        self.bm25 = bm25

    def expand_neighbors(self, chunks: List[ScoredChunk]) -> List[ScoredChunk]:
        """Public wrapper: pull in the chunks surrounding each hit."""
        return self._with_neighbors(chunks)

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
        *,
        expand_neighbors: bool = True,
    ) -> List[ScoredChunk]:
        k = k or self.top_k
        if not query.strip():
            return []
        total = self.store.count()
        if total == 0:
            return []

        candidate_k = max(self.candidate_k, k)
        if self.use_bm25 and self.bm25 is None:
            logger.debug("BM25 index not attached, dense-only retrieval")
        pool = self._candidate_pool(query, candidate_k, where)

        fused = self._fuse(pool)
        fused = self._language_boost(fused, query)

        if self.use_mmr and len(fused) > k:
            fused = self._mmr(query, fused, k)

        selected = fused[:k]
        if expand_neighbors and self.neighbor_window > 0:
            selected = self._with_neighbors(selected)
        return selected

    def dense_only(
        self, query: str, k: Optional[int] = None, where: Optional[Dict[str, Any]] = None
    ) -> List[ScoredChunk]:
        k = k or self.top_k
        return [
            ScoredChunk(document=doc, score=score, vector_score=score, vector_rank=rank)
            for rank, (doc, score) in enumerate(self.store.similarity_search(query, k, where))
        ]

    # ------------------------------------------------------------- branches
    def _candidate_pool(
        self, query: str, candidate_k: int, where: Optional[Dict[str, Any]]
    ) -> Dict[str, ScoredChunk]:
        pool: Dict[str, ScoredChunk] = {}

        try:
            for rank, (doc, score) in enumerate(
                self.store.similarity_search(query, candidate_k, where)
            ):
                key = str(doc.metadata.get("chunk_id") or doc.page_content[:80])
                chunk = pool.get(key)
                if chunk is None:
                    chunk = ScoredChunk(document=doc)
                    pool[key] = chunk
                chunk.vector_score = max(chunk.vector_score, float(score))
                chunk.vector_rank = rank if chunk.vector_rank is None else min(chunk.vector_rank, rank)
        except Exception as exc:  # embedding endpoint hiccup must not kill BM25
            logger.error("dense retrieval failed: %s", exc)

        if self.use_bm25 and self.bm25 is not None:
            try:
                for rank, hit in enumerate(self.bm25.search(query, candidate_k, where)):
                    key = str(hit.document.metadata.get("chunk_id") or hit.document.page_content[:80])
                    chunk = pool.get(key)
                    if chunk is None:
                        chunk = ScoredChunk(document=hit.document)
                        pool[key] = chunk
                    chunk.bm25_score = max(chunk.bm25_score, float(hit.score))
                    chunk.bm25_rank = rank if chunk.bm25_rank is None else min(chunk.bm25_rank, rank)
            except Exception as exc:  # pragma: no cover
                logger.error("BM25 retrieval failed: %s", exc)

        return pool

    def _fuse(self, pool: Dict[str, ScoredChunk]) -> List[ScoredChunk]:
        chunks = list(pool.values())
        if not chunks:
            return []

        if self.fusion == "weighted":
            max_vec = max((c.vector_score for c in chunks), default=0.0) or 1.0
            max_bm25 = max((c.bm25_score for c in chunks), default=0.0) or 1.0
            for chunk in chunks:
                vec = chunk.vector_score / max_vec if max_vec else 0.0
                sparse = chunk.bm25_score / max_bm25 if max_bm25 else 0.0
                branch_count = (1 if chunk.vector_rank is not None else 0) + (
                    1 if chunk.bm25_rank is not None else 0
                )
                if branch_count == 2:
                    chunk.score = self.alpha * vec + (1 - self.alpha) * sparse
                elif chunk.vector_rank is not None:
                    chunk.score = vec * 0.85  # down-weight single-branch hits
                else:
                    chunk.score = sparse * 0.85
        else:  # reciprocal rank fusion
            for chunk in chunks:
                score = 0.0
                if chunk.vector_rank is not None:
                    score += self.alpha / (self.rrf_k + chunk.vector_rank + 1)
                if chunk.bm25_rank is not None:
                    score += (1 - self.alpha) / (self.rrf_k + chunk.bm25_rank + 1)
                chunk.score = score

        chunks.sort(key=lambda c: c.score, reverse=True)
        # Normalise to 0..1 (top hit == 1.0) so reported scores are readable;
        # branch scores above keep the raw evidence.
        top = max((c.score for c in chunks), default=0.0)
        if top > 0:
            for chunk in chunks:
                chunk.score = chunk.score / top
        return chunks

    def _language_boost(self, chunks: List[ScoredChunk], query: str) -> List[ScoredChunk]:
        if not self.lang_boost or not chunks:
            return chunks
        query_lang = detect_language(query)
        if query_lang == "mixed":
            return chunks
        for chunk in chunks:
            doc_lang = str(chunk.metadata.get("lang", ""))
            if doc_lang == query_lang:
                chunk.score *= 1.0 + self.lang_boost
            elif doc_lang in ("zh", "en") and doc_lang != query_lang:
                chunk.score *= 1.0 - self.lang_boost * 0.5
        chunks.sort(key=lambda c: c.score, reverse=True)
        top = max((c.score for c in chunks), default=0.0) or 1.0
        for chunk in chunks:
            chunk.score /= top
        return chunks

    # ------------------------------------------------------------------ MMR
    def _mmr(self, query: str, chunks: List[ScoredChunk], k: int) -> List[ScoredChunk]:
        import numpy as np

        ids = [c.chunk_id for c in chunks if c.chunk_id]
        vectors = self.store.get_embeddings(ids) if ids else {}
        if not vectors:
            return chunks

        available = [(c, vectors[c.chunk_id]) for c in chunks if c.chunk_id in vectors]
        if len(available) < 2:
            return chunks

        max_score = max(c.score for c, _ in available) or 1.0
        similarity = np.array([c.score / max_score for c, _ in available], dtype=float)
        matrix = np.array([vec for _, vec in available], dtype=float)
        # normalise for cosine similarity
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms

        selected: List[int] = []
        candidates = list(range(len(available)))
        sim_cache = matrix @ matrix.T

        while candidates and len(selected) < k:
            if not selected:
                best = int(max(candidates, key=lambda i: similarity[i]))
            else:
                best, best_value = None, -1e9
                for index in candidates:
                    diversity_penalty = max(sim_cache[index, j] for j in selected)
                    value = self.mmr_lambda * similarity[index] - (1 - self.mmr_lambda) * diversity_penalty
                    if value > best_value:
                        best, best_value = index, value
                best = int(best) if best is not None else candidates[0]
            selected.append(best)
            candidates.remove(best)

        chosen = [available[i][0] for i in selected]
        # keep original fused order for stable, explainable ranking output
        order = {id(chunk): rank for rank, chunk in enumerate(available)}
        chosen.sort(key=lambda c: order.get(id(c), 0))
        return chosen + [c for c in chunks if c not in chosen]

    # ------------------------------------------------------------- neighbours
    def _with_neighbors(self, chunks: List[ScoredChunk]) -> List[ScoredChunk]:
        if not chunks or self.neighbor_window <= 0:
            return chunks
        doc_ids = {str(c.metadata.get("doc_id", "")) for c in chunks if c.metadata.get("doc_id")}
        if not doc_ids:
            return chunks
        try:
            all_docs = self.store.get_documents_by_doc_ids(sorted(doc_ids))
        except AttributeError:  # pragma: no cover - custom store without the helper
            all_docs = self.store.get_all()
        except Exception as exc:  # pragma: no cover
            logger.debug("neighbour expansion skipped: %s", exc)
            return chunks

        by_doc: Dict[str, Dict[int, Document]] = {}
        for doc in all_docs:
            doc_id = str(doc.metadata.get("doc_id", ""))
            if doc_id not in doc_ids:
                continue
            by_doc.setdefault(doc_id, {})[int(doc.metadata.get("chunk_index", -1))] = doc

        seen = {c.chunk_id for c in chunks}
        merged: List[ScoredChunk] = []
        for chunk in chunks:
            merged.append(chunk)
            doc_id = str(chunk.metadata.get("doc_id", ""))
            index = int(chunk.metadata.get("chunk_index", -1))
            siblings = by_doc.get(doc_id, {})
            for offset in range(1, self.neighbor_window + 1):
                for position in (index - offset, index + offset):
                    neighbour = siblings.get(position)
                    if neighbour is None:
                        continue
                    neighbour_id = str(neighbour.metadata.get("chunk_id", ""))
                    if neighbour_id in seen:
                        continue
                    seen.add(neighbour_id)
                    merged.append(
                        ScoredChunk(
                            document=neighbour,
                            score=chunk.score * 0.5,
                            vector_score=0.0,
                            bm25_score=0.0,
                            neighbor=True,
                        )
                    )
        return merged
