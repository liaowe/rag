"""A tiny local vector store with a Chroma-compatible surface.

Why does this exist?  ``chromadb`` 1.x ships its HNSW core as a prebuilt Rust
extension; on some older x86-64 CPUs that build crashes with an access violation
(``0xC0000005``) inside ``create_collection``.  Rather than leaving the project
unusable on such machines, the engine can transparently fall back to this
pure-Python/numpy store, which implements the same methods the retriever and the
engine call:

    add_documents, delete_source, delete_where, reset, count, get_all,
    get_embeddings, similarity_search, similarity_search_by_vector,
    manifest, meta, sources, stats

Data lives in ``<chroma_dir>/<collection>.local.jsonl`` (one record per chunk),
so it stays inspectable and portable.  Chroma remains the default backend; this
one is selected only when ``BRAG_VECTOR_BACKEND=local`` or when the startup probe
detects that the native chromadb core is unusable.

4、向量与存储：本地numpy回退实现：JSONL + `.npy` 向量矩阵缓存，支持 `where` 过滤
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from bilingual_rag.filters import matches_where
from bilingual_rag.locking import FileLock
from bilingual_rag.logging_utils import get_logger
from bilingual_rag.store import EmbeddingMismatchError, IndexMeta, Manifest

logger = get_logger("store.local")

try:  # orjson is ~3x faster and ships with chromadb
    import orjson as _orjson
except ImportError:  # pragma: no cover - optional dependency
    _orjson = None


def _dumps(record: Dict[str, Any]) -> str:
    if _orjson is not None:
        return _orjson.dumps(record).decode("utf-8")
    return json.dumps(record, ensure_ascii=False)


def _loads(line: str) -> Dict[str, Any]:
    if _orjson is not None:
        return _orjson.loads(line)
    return json.loads(line)


class LocalVectorStore:
    """Brute-force cosine store; perfectly fine up to ~100k chunks."""

    backend = "local"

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
        self.records_path = self.persist_directory / f"{collection_name}.local.jsonl"

        self.meta = IndexMeta.load(self.meta_path)
        if not allow_mismatch and self.meta.embedding_space and self.meta.embedding_space != embedding_space:
            raise EmbeddingMismatchError(
                "The existing index was built with a different embedding model:\n"
                f"  index : {self.meta.embedding_space}\n"
                f"  config: {self.embedding_space}\n"
                "Rebuild it with:  python -m bilingual_rag.cli index --rebuild"
            )
        self.manifest = Manifest.load(self.manifest_path)
        self._records: Dict[str, Dict[str, Any]] = {}
        self._matrix = None
        self._matrix_ids: List[str] = []
        self._write_lock = FileLock(self.persist_directory / f"{collection_name}.write.lock")
        self._load()

        self.meta.embedding_space = embedding_space
        self.meta.collection = collection_name
        self.meta.chunk_size = chunk_size or self.meta.chunk_size
        self.meta.chunk_overlap = chunk_overlap or self.meta.chunk_overlap

    # ------------------------------------------------------------- persistence
    def _load(self) -> None:
        if not self.records_path.exists():
            return
        loaded = 0
        skipped = 0
        try:
            with self.records_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = _loads(line)
                        self._records[record["id"]] = record
                        loaded += 1
                    except (ValueError, KeyError):
                        # A truncated line must not hide the rest of the corpus.
                        skipped += 1
                        continue
        except OSError as exc:
            logger.warning("could not read %s: %s", self.records_path, exc)
            return
        if skipped:
            logger.warning(
                "skipped %d malformed record(s) in %s", skipped, self.records_path.name
            )

    def _save(self) -> None:
        tmp = self.records_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for record in self._records.values():
                handle.write(_dumps(record) + "\n")
        os.replace(tmp, self.records_path)
        # vectors changed: the fast-load matrix cache is stale
        self._drop_matrix_cache()

    def _invalidate(self) -> None:
        self._matrix = None
        self._matrix_ids = []

    @property
    def _matrix_path(self) -> Path:
        return self.persist_directory / f"{self.collection_name}.vectors.npy"

    @property
    def _matrix_ids_path(self) -> Path:
        return self.persist_directory / f"{self.collection_name}.vectors.ids.json"

    def _drop_matrix_cache(self) -> None:
        for path in (self._matrix_path, self._matrix_ids_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:  # pragma: no cover
                pass

    def save_meta(self) -> None:
        self.meta.updated_at = time.time()
        self.meta.save(self.meta_path)

    # ---------------------------------------------------------------- writing
    def add_documents(self, documents: Sequence[Document], batch_size: int = 256) -> int:
        if not documents:
            return 0
        texts = [d.page_content for d in documents]
        # Embed before locking: the API call can be slow and must not block readers.
        vectors = self.embeddings.embed_documents(texts)
        with self._write_lock:
            # Re-read under the lock so concurrent writers never lose chunks.
            self._records.clear()
            self._load()
            for document, vector in zip(documents, vectors):
                chunk_id = str(document.metadata.get("chunk_id") or f"c{len(self._records)}")
                self._records[chunk_id] = {
                    "id": chunk_id,
                    "text": document.page_content,
                    "metadata": document.metadata,
                    "vector": [float(x) for x in vector],
                }
                self.meta.dim = len(vector)
            self._save()
        self._invalidate()
        self.save_meta()
        return len(documents)

    def delete_where(self, where: Dict[str, Any]) -> int:
        with self._write_lock:
            self._records.clear()
            self._load()
            doomed = [
                key for key, record in self._records.items()
                if matches_where(record.get("metadata") or {}, where)
            ]
            for key in doomed:
                self._records.pop(key, None)
            if doomed:
                self._save()
        if doomed:
            self._invalidate()
        return len(doomed)

    def delete_source(self, source: str) -> int:
        return self.delete_where({"source": source})

    def reset(self) -> None:
        with self._write_lock:
            self._records.clear()
            self._save()
        self._invalidate()
        self.manifest.entries.clear()
        self.manifest.save()
        self.meta.dim = 0
        self.save_meta()

    # ---------------------------------------------------------------- reading
    def count(self) -> int:
        return len(self._records)

    def get_all(self, where: Optional[Dict[str, Any]] = None) -> List[Document]:
        documents: List[Document] = []
        for record in self._records.values():
            metadata = record.get("metadata") or {}
            if where and not matches_where(metadata, where):
                continue
            documents.append(Document(page_content=record.get("text", ""), metadata=metadata))
        return documents

    def get_documents_by_doc_ids(self, doc_ids: Sequence[str]) -> List[Document]:
        """Fetch chunks of a handful of documents without scanning the corpus."""
        wanted = set(doc_ids)
        documents: List[Document] = []
        for record in self._records.values():
            metadata = record.get("metadata") or {}
            if metadata.get("doc_id") in wanted:
                documents.append(Document(page_content=record.get("text", ""), metadata=metadata))
        return documents

    def get_embeddings(self, ids: Sequence[str]) -> Dict[str, List[float]]:
        return {
            key: list(self._records[key]["vector"])
            for key in ids
            if key in self._records
        }

    def _ensure_matrix(self) -> None:
        if self._matrix is not None:
            return
        import numpy as np

        ids = list(self._records)
        if not ids:
            self._matrix_ids = []
            self._matrix = np.zeros((0, 1), dtype="float32")
            return

        # Fast path: reuse the matrix written after the last save (loading 18k x 1024
        # python floats from JSON takes ~10s, the .npy file loads in milliseconds).
        if self._matrix_path.exists() and self._matrix_ids_path.exists():
            try:
                cached_ids = json.loads(self._matrix_ids_path.read_text(encoding="utf-8"))
                matrix = np.load(self._matrix_path)
                if cached_ids == ids and matrix.shape[0] == len(ids):
                    self._matrix = matrix.astype("float32", copy=False)
                    self._matrix_ids = ids
                    return
            except Exception as exc:  # pragma: no cover - corrupt cache
                logger.debug("ignoring vector matrix cache: %s", exc)

        self._matrix_ids = ids
        matrix = np.array([self._records[key]["vector"] for key in ids], dtype="float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms
        self._matrix = matrix
        try:
            tmp_matrix = self._matrix_path.with_suffix(".tmp.npy")
            tmp_ids = self._matrix_ids_path.with_suffix(".tmp.json")
            np.save(tmp_matrix, matrix)
            tmp_ids.write_text(json.dumps(ids), encoding="utf-8")
            os.replace(tmp_matrix, self._matrix_path)
            os.replace(tmp_ids, self._matrix_ids_path)
        except OSError as exc:  # pragma: no cover - disk issues
            logger.debug("could not write vector matrix cache: %s", exc)

    def similarity_search_by_vector(
        self,
        vector: Sequence[float],
        k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        import numpy as np

        if not self._records:
            return []
        self._ensure_matrix()
        query = np.asarray(vector, dtype="float32")
        norm = float(np.linalg.norm(query)) or 1.0
        query = query / norm
        if self._matrix.shape[1] != query.shape[0]:
            raise EmbeddingMismatchError(
                f"query vector dim {query.shape[0]} != index dim {self._matrix.shape[1]}; "
                "rebuild the index"
            )
        scores = self._matrix @ query
        order = scores.argsort()[::-1]
        results: List[Tuple[Document, float]] = []
        for index in order:
            record = self._records[self._matrix_ids[index]]
            metadata = record.get("metadata") or {}
            if where and not matches_where(metadata, where):
                continue
            results.append((Document(page_content=record.get("text", ""), metadata=metadata),
                            float(scores[index])))
            if len(results) >= k:
                break
        return results

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        if not self._records:
            return []
        vector = self.embeddings.embed_query(query)
        return self.similarity_search_by_vector(vector, k, where)

    # ---------------------------------------------------------------- helpers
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
            "backend": "local-json",
            "chunks": len(documents),
            "documents": len(by_source),
            "by_language": by_lang,
            "by_source": by_source,
            "embedding_space": self.embedding_space,
            "dim": self.meta.dim,
            "persist_directory": str(self.persist_directory),
            "updated_at": self.meta.updated_at,
        }
