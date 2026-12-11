"""Chroma vector store wrapper with incremental indexing support.

Responsibilities
----------------
* create/open a persistent Chroma collection with the configured embedding model
* detect an embedding-model change (dimension mismatch would silently destroy
  recall) and fail with an actionable message
* add / delete chunks, query by vector or metadata
* maintain ``data/manifest.json`` so re-indexing only touches changed files

4、向量与存储：Chroma 封装：集合创建、维度/模型校验、增删查
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from bilingual_rag.logging_utils import get_logger

logger = get_logger("store")

MANIFEST_VERSION = 1


class EmbeddingMismatchError(RuntimeError):
    """Raised when the on-disk index was built with a different embedding model."""


@dataclass
class IndexMeta:
    embedding_space: str = ""
    chunk_size: int = 0
    chunk_overlap: int = 0
    collection: str = ""
    dim: int = 0
    updated_at: float = 0.0

    @classmethod
    def load(cls, path: Path) -> "IndexMeta":
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return cls()
        return cls(
            embedding_space=data.get("embedding_space", ""),
            chunk_size=int(data.get("chunk_size", 0)),
            chunk_overlap=int(data.get("chunk_overlap", 0)),
            collection=data.get("collection", ""),
            dim=int(data.get("dim", 0)),
            updated_at=float(data.get("updated_at", 0.0)),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class Manifest:
    """Tracks which files are indexed, keyed by a stable relative source path."""

    path: Path
    entries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    version: int = MANIFEST_VERSION

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        manifest = cls(path=path)
        if not path.exists():
            return manifest
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("manifest %s is unreadable, starting fresh", path)
            return manifest
        manifest.version = payload.get("version", MANIFEST_VERSION)
        manifest.entries = payload.get("entries", {}) or {}
        return manifest

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "updated_at": time.time(),
            "files": len(self.entries),
            "chunks": sum(int(e.get("chunks", 0)) for e in self.entries.values()),
            "entries": self.entries,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ api
    def is_fresh(self, source: str, sha1: str) -> bool:
        entry = self.entries.get(source)
        return bool(entry and entry.get("sha1") == sha1)

    def set(self, source: str, sha1: str, chunks: int, doc_id: str, size: int) -> None:
        self.entries[source] = {
            "sha1": sha1,
            "chunks": chunks,
            "doc_id": doc_id,
            "size": size,
            "indexed_at": time.time(),
        }

    def drop(self, source: str) -> bool:
        return self.entries.pop(source, None) is not None

    @property
    def total_chunks(self) -> int:
        return sum(int(e.get("chunks", 0)) for e in self.entries.values())


class ChromaStore:
    """Small, explicit wrapper around ``langchain_chroma.Chroma``."""

    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: Path,
        collection_name: str,
        embedding_space: str,
        *,
        chunk_size: int = 0,
        chunk_overlap: int = 0,
        allow_mismatch: bool = False,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_space = embedding_space
        self.embeddings = embeddings
        self.meta_path = self.persist_directory / f"{collection_name}.meta.json"
        self.manifest_path = self.persist_directory.parent / "manifest.json"

        self.meta = IndexMeta.load(self.meta_path)
        if not allow_mismatch:
            self._check_embedding_space()

        from langchain_chroma import Chroma

        self._store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(self.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.manifest = Manifest.load(self.manifest_path)

        self.meta.embedding_space = embedding_space
        self.meta.collection = collection_name
        self.meta.chunk_size = chunk_size or self.meta.chunk_size
        self.meta.chunk_overlap = chunk_overlap or self.meta.chunk_overlap

    # ------------------------------------------------------------- lifecycle
    def _check_embedding_space(self) -> None:
        if not self.meta.embedding_space:
            return
        if self.meta.embedding_space != self.embedding_space:
            raise EmbeddingMismatchError(
                "The existing Chroma index was built with a different embedding model:\n"
                f"  index : {self.meta.embedding_space}\n"
                f"  config: {self.embedding_space}\n"
                "Rebuild it with:  python -m bilingual_rag.cli index --rebuild"
            )

    def save_meta(self) -> None:
        self.meta.updated_at = time.time()
        self.meta.save(self.meta_path)

    # --------------------------------------------------------------- writing
    def add_documents(self, documents: Sequence[Document], batch_size: int = 256) -> int:
        if not documents:
            return 0
        ids = [str(d.metadata.get("chunk_id") or "") for d in documents]
        ids = [i if i else None for i in ids]
        total = 0
        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]
            batch_ids = ids[start:start + batch_size]
            kwargs = {"ids": batch_ids} if all(batch_ids) else {}
            self._store.add_documents(list(batch), **kwargs)
            total += len(batch)
        if documents and self.meta.dim == 0:
            self.meta.dim = self._probe_dimension()
        self.save_meta()
        return total

    def delete_where(self, where: Dict[str, Any]) -> int:
        """Delete every chunk matching a Chroma metadata filter."""
        try:
            existing = self._store.get(where=where, include=[])
        except Exception as exc:  # pragma: no cover - chroma version differences
            logger.debug("get(where=...) failed: %s", exc)
            existing = {}
        ids = existing.get("ids") or []
        if ids:
            self._store.delete(ids=ids)
        return len(ids)

    def delete_source(self, source: str) -> int:
        return self.delete_where({"source": source})

    def reset(self) -> None:
        logger.warning("dropping collection %s", self.collection_name)
        try:
            self._store.reset_collection()
        except Exception:
            self._store.delete_collection()
            from langchain_chroma import Chroma

            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_directory),
                collection_metadata={"hnsw:space": "cosine"},
            )
        self.manifest.entries.clear()
        self.manifest.save()
        self.meta.dim = 0
        self.save_meta()

    # --------------------------------------------------------------- reading
    def count(self) -> int:
        try:
            return int(self._store._collection.count())
        except Exception:  # pragma: no cover
            return len(self.get_all())

    def get_all(self, where: Optional[Dict[str, Any]] = None) -> List[Document]:
        payload = self._store.get(where=where, include=["documents", "metadatas"])
        documents: List[Document] = []
        for text, meta in zip(payload.get("documents", []), payload.get("metadatas", [])):
            if text is None:
                continue
            documents.append(Document(page_content=text, metadata=meta or {}))
        return documents

    def get_documents_by_doc_ids(self, doc_ids: Sequence[str]) -> List[Document]:
        """Fetch chunks of a handful of documents with a metadata filter."""
        ids = list(doc_ids)
        if not ids:
            return []
        try:
            payload = self._store.get(
                where={"doc_id": {"$in": ids}}, include=["documents", "metadatas"]
            )
        except Exception as exc:  # pragma: no cover - chroma version differences
            logger.debug("doc_id filter failed, falling back to full scan: %s", exc)
            return [doc for doc in self.get_all() if doc.metadata.get("doc_id") in set(ids)]
        documents: List[Document] = []
        for text, meta in zip(payload.get("documents", []), payload.get("metadatas", [])):
            if text is None:
                continue
            documents.append(Document(page_content=text, metadata=meta or {}))
        return documents

    def get_embeddings(self, ids: Sequence[str]) -> Dict[str, List[float]]:
        if not ids:
            return {}
        payload = self._store.get(ids=list(ids), include=["embeddings"])
        vectors = payload.get("embeddings")
        if vectors is None:  # pragma: no cover - very old chroma
            return {}
        return {
            str(identifier): [float(x) for x in vector]
            for identifier, vector in zip(payload.get("ids", []), vectors)
            if vector is not None
        }

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Return ``(document, cosine_similarity)`` pairs, highest first."""
        if self.count() == 0:
            return []
        results = self._store.similarity_search_with_score(query, k=k, filter=where)
        pairs: List[Tuple[Document, float]] = []
        for document, distance in results:
            score = 1.0 - float(distance) if float(distance) <= 1.0 else 0.0
            document.metadata["_distance"] = float(distance)
            pairs.append((document, score))
        return pairs

    def similarity_search_by_vector(
        self,
        vector: Sequence[float],
        k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        if self.count() == 0:
            return []
        results = self._store.similarity_search_by_vector_with_relevance_scores(
            list(vector), k=k, filter=where
        )
        return [(doc, float(score)) for doc, score in results]

    # ---------------------------------------------------------------- helpers
    def _probe_dimension(self) -> int:
        try:
            return len(self.embeddings.embed_query("dimension probe 维度探测"))
        except Exception as exc:  # pragma: no cover
            logger.warning("could not probe embedding dimension: %s", exc)
            return 0

    def sources(self) -> List[str]:
        return sorted(self.manifest.entries.keys())

    def stats(self) -> Dict[str, Any]:
        documents = self.get_all()
        by_lang: Dict[str, int] = {}
        by_source: Dict[str, int] = {}
        for doc in documents:
            lang = str(doc.metadata.get("lang", "?"))
            by_lang[lang] = by_lang.get(lang, 0) + 1
            source = str(doc.metadata.get("source", "?"))
            by_source[source] = by_source.get(source, 0) + 1
        return {
            "collection": self.collection_name,
            "backend": "chroma",
            "chunks": len(documents),
            "documents": len(by_source),
            "by_language": by_lang,
            "by_source": by_source,
            "embedding_space": self.embedding_space,
            "dim": self.meta.dim,
            "persist_directory": str(self.persist_directory),
            "updated_at": self.meta.updated_at,
        }
