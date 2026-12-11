"""The RAG engine: indexing, hybrid retrieval and answer generation.

Typical use::

    from bilingual_rag import RagEngine, Settings

    engine = RagEngine(Settings.from_env())
    engine.index()                       # parse + chunk + embed + store
    answer = engine.ask("健康档案包括哪些内容？")
    print(answer.text)
    for cite in answer.citations:
        print(cite.marker, cite.source, cite.page)

Without an LLM configured the engine still answers, extractively, from the best
matching passages; that keeps the project usable with zero API keys.

编排：解析 → 分片 → 向量化 → 写库 → 重建 BM25 → 更新 manifest

5、检索编排：`RagEngine`：`search/ask/stream_answer`；决定走普通 / 多跳汇总 / 全量枚举；上下文预算、引用、拒答

7、生成回答：_generate开头的：组装提示词 → 调模型 → 解析引用 → 无证据时拒答或模型知识兜底；拒答/兜底
           ask/stream — 预算/引用
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple


from bilingual_rag.chunking import BilingualSplitter, ChunkStats
from bilingual_rag.config import Settings
from bilingual_rag.enumerate import (
    first_seen_order,
    is_enumeration_question,
    mine_quoted_items,
    question_term,
    scan_term_chunks,
)
from bilingual_rag.filters import sources_in_where
from bilingual_rag.llm import build_chat_model, describe_llm
from bilingual_rag.loaders import (
    LoadStats,
    file_sha1,
    iter_input_files,
    load_paths,
)
from bilingual_rag.logging_utils import get_logger
from bilingual_rag.prompts import (
    GROUNDED_FALLBACK,
    build_condense_prompt,
    build_deep_prompt,
    build_enum_prompt,
    build_enum_extract_prompt,
    build_enum_filter_prompt,
    build_enum_canonical_prompt,
    build_entity_filter_prompt,
    build_expansion_prompt,
    build_knowledge_prompt,
    build_rag_prompt,
    build_rerank_prompt,
    render_history,
    select_context_chunks,
)
from bilingual_rag.retrieval.bm25 import BM25Cache, BM25Index
from bilingual_rag.retrieval.hybrid import HybridRetriever, ScoredChunk
from bilingual_rag.timeline import (
    NarrativeIndex,
    discover_entities,
    extract_candidates,
    render_timeline,
    resolve_entity_aliases,
    sources_for_books,
)
from bilingual_rag.text_utils import (
    clean_for_display,
    detect_language,
    lexical_overlap,
    normalize_query,
    split_sentences,
    strip_context_header,
    tokenize,
)

logger = get_logger("engine")

_CITATION_RE = re.compile(r"[\[［〔【]\s*(\d{1,2})\s*[\]］〕】]")
_JSON_ARRAY_RE = re.compile(r"\[[^\[\]]*\]", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_JSON_STRING_RE = re.compile(r'"([^"\\]*(?:\\.[^"\\]*)*)"')


def _has_citation(text: str) -> bool:
    return bool(_CITATION_RE.search(text or ""))


def _parse_str_list(raw: str) -> List[str]:
    """Extract a JSON string array from a model reply (tolerates extra prose)."""
    raw = raw or ""
    for match in _JSON_ARRAY_RE.finditer(raw):
        try:
            import json

            value = json.loads(match.group(0))
        except (ValueError, TypeError):
            continue
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return [item for item in value]
    # fallback: quoted strings on separate lines
    return [match.group(1) for match in _JSON_STRING_RE.finditer(raw)]


def _parse_int_list(raw: str) -> List[int]:
    """Extract a JSON integer array (e.g. the reranker's chosen passage numbers)."""
    raw = raw or ""
    for match in _JSON_ARRAY_RE.finditer(raw):
        try:
            import json

            value = json.loads(match.group(0))
        except (ValueError, TypeError):
            continue
        if isinstance(value, list):
            numbers: List[int] = []
            for item in value:
                try:
                    numbers.append(int(item))
                except (TypeError, ValueError):
                    continue
            return numbers
    return [int(token) for token in re.findall(r"\b\d{1,3}\b", raw)]


def _parse_expansion(raw: str, count: int) -> Dict[str, Any]:
    """Parse the query-planner reply: a JSON object, or a legacy JSON array."""
    import json

    text = raw or ""
    plan: Dict[str, Any] = {"queries": [], "entities": []}
    object_match = _JSON_OBJECT_RE.search(text)
    if object_match:
        try:
            value = json.loads(object_match.group(0))
        except (ValueError, TypeError):
            value = None
        if isinstance(value, dict):
            queries = value.get("queries") or value.get("sub_queries") or []
            if isinstance(queries, list):
                plan["queries"] = [str(item) for item in queries if str(item).strip()]
            entities = value.get("entities") or []
            if isinstance(entities, list):
                plan["entities"] = [item for item in entities if item]
            if plan["queries"] or plan["entities"]:
                return plan

    # legacy: a bare JSON array of queries
    plan["queries"] = _parse_str_list(text)
    return plan


# --------------------------------------------------------------------------- #
# Result objects
# --------------------------------------------------------------------------- #
@dataclass
class Citation:
    index: int                 # 1-based number used in the answer text
    source: str
    page: int
    section: str = ""
    lang: str = ""
    score: float = 0.0
    snippet: str = ""
    chunk_id: str = ""

    @property
    def marker(self) -> str:
        return f"[{self.index}]"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "marker": self.marker,
            "source": self.source,
            "page": self.page,
            "section": self.section,
            "lang": self.lang,
            "score": round(float(self.score), 6),
            "snippet": self.snippet,
            "chunk_id": self.chunk_id,
        }

    def __str__(self) -> str:  # pragma: no cover - display helper
        location = self.source + (f" p.{self.page}" if self.page else "")
        return f"{self.marker} {location}"


@dataclass
class Answer:
    question: str
    text: str
    citations: List[Citation] = field(default_factory=list)
    contexts: List[Dict[str, Any]] = field(default_factory=list)
    lang: str = "en"
    mode: str = "llm"           # llm | extractive
    cached: bool = False
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    usage: Dict[str, Any] = field(default_factory=dict)
    rewritten_question: Optional[str] = None
    sub_queries: List[str] = field(default_factory=list)
    stage_timings: Dict[str, float] = field(default_factory=dict)

    @property
    def sources(self) -> List[str]:
        seen, ordered = set(), []
        for cite in self.citations:
            label = cite.source
            if label not in seen:
                seen.add(label)
                ordered.append(label)
        return ordered

    def as_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.text,
            "mode": self.mode,
            "lang": self.lang,
            "cached": self.cached,
            "rewritten_question": self.rewritten_question,
            "sub_queries": self.sub_queries,
            "citations": [c.as_dict() for c in self.citations],
            "contexts": self.contexts,
            "usage": self.usage,
            "timings_ms": {
                "retrieval": round(self.retrieval_ms, 1),
                "generation": round(self.generation_ms, 1),
                "total": round(self.total_ms, 1),
                **{key: round(value, 1) for key, value in self.stage_timings.items()},
            },
        }

    def render(self, show_contexts: bool = False) -> str:
        lines = [self.text.strip()]
        if self.citations:
            lines.append("")
            lines.append("Sources / 参考资料:")
            for cite in self.citations:
                location = cite.source + (f" p.{cite.page}" if cite.page else "")
                if cite.section:
                    location += f" · {cite.section}"
                lines.append(f"  {cite.marker} {location}  (score={cite.score:.3f})")
                if cite.snippet:
                    lines.append(f"      {cite.snippet}")
        if show_contexts:
            lines.append("")
            lines.append(f"Retrieved {len(self.contexts)} context chunks "
                         f"({self.total_ms:.0f} ms).")
        return "\n".join(lines)


@dataclass
class SearchHit:
    score: float
    source: str
    page: int
    section: str
    lang: str
    chunk_id: str
    text: str
    neighbor: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 6),
            "source": self.source,
            "page": self.page,
            "section": self.section,
            "lang": self.lang,
            "chunk_id": self.chunk_id,
            "neighbor": self.neighbor,
            "text": self.text,
        }


@dataclass
class IndexReport:
    files_indexed: int = 0
    files_skipped: int = 0
    files_removed: int = 0
    chunks_added: int = 0
    chunks_deleted: int = 0
    total_chunks: int = 0
    elapsed_s: float = 0.0
    ocr_pages: int = 0
    chunk_stats: Dict[str, Any] = field(default_factory=dict)
    skipped_files: List[str] = field(default_factory=list)
    no_text_files: List[Dict[str, str]] = field(default_factory=list)
    documents: List[str] = field(default_factory=list)
    per_file: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "files_indexed": self.files_indexed,
            "files_skipped": self.files_skipped,
            "files_removed": self.files_removed,
            "chunks_added": self.chunks_added,
            "chunks_deleted": self.chunks_deleted,
            "total_chunks": self.total_chunks,
            "elapsed_s": round(self.elapsed_s, 2),
            "ocr_pages": self.ocr_pages,
            "chunk_stats": self.chunk_stats,
            "skipped_files": self.skipped_files,
            "no_text_files": self.no_text_files,
            "documents": self.documents,
            "per_file": self.per_file,
        }

    def render(self) -> str:
        lines = [
            f"Indexed {self.files_indexed} file(s), skipped {self.files_skipped}, "
            f"removed {self.files_removed}.",
            f"Chunks: +{self.chunks_added} / -{self.chunks_deleted} "
            f"=> {self.total_chunks} total in {self.elapsed_s:.1f}s."
            + (f" OCR pages: {self.ocr_pages}." if self.ocr_pages else ""),
        ]
        if self.chunk_stats:
            lines.append(f"Chunk stats: {self.chunk_stats}")
        if self.no_text_files:
            lines.append("Files without extractable text / 未能提取文本的文件:")
            for item in self.no_text_files:
                lines.append(f"  - {item.get('source')}: {item.get('reason')}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class RagEngine:
    """Ties loading, chunking, embedding, retrieval and generation together."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        embeddings: Any = None,
        llm: Any = None,
        allow_embedding_mismatch: bool = False,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.settings.ensure_dirs()

        if embeddings is None:
            from bilingual_rag.embeddings import build_embeddings

            embeddings = build_embeddings(self.settings)
        self.embeddings = embeddings

        from bilingual_rag.vectorstore import open_store

        self.store = open_store(self.settings, embeddings, allow_mismatch=allow_embedding_mismatch)

        self.retriever = HybridRetriever(
            self.store,
            bm25=None,
            top_k=self.settings.top_k,
            candidate_k=self.settings.candidate_k,
            alpha=self.settings.alpha,
            fusion=self.settings.fusion,
            rrf_k=self.settings.rrf_k,
            use_bm25=self.settings.use_bm25,
            use_mmr=self.settings.use_mmr,
            mmr_lambda=self.settings.mmr_lambda,
            lang_boost=self.settings.lang_boost,
            neighbor_window=self.settings.neighbor_window,
        )
        self._bm25_cache = BM25Cache(self.settings.data_dir / f"bm25-{self.settings.collection}.pkl")
        self._bm25: Optional[BM25Index] = None

        self.llm = llm if llm is not None else build_chat_model(self.settings)
        self._rag_prompt = build_rag_prompt()
        self._condense_prompt = build_condense_prompt()
        self._expansion_prompt = build_expansion_prompt()
        self._rerank_prompt = build_rerank_prompt()
        self._knowledge_prompt = build_knowledge_prompt()
        self._deep_prompt = build_deep_prompt()
        self._entity_prompt = build_entity_filter_prompt()
        self._enum_prompt = build_enum_prompt()
        self._enum_extract_prompt = build_enum_extract_prompt()
        self._enum_filter_prompt = build_enum_filter_prompt()
        self._enum_canonical_prompt = build_enum_canonical_prompt()
        self._answer_cache: "OrderedDict[str, Answer]" = OrderedDict()
        self._plan_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._narrative: Optional[NarrativeIndex] = None
        self._narrative_count = -1
        self._narrative_sources: Optional[frozenset] = None
        self._discovery_cache: Dict[Any, List[str]] = {}

        logger.info("engine ready: %s chunks, llm=%s",
                    self.store.count(), describe_llm(self.settings))

    # ------------------------------------------------------------------ index
    def index(
        self,
        files: Optional[Sequence[Path]] = None,
        *,
        rebuild: bool = False,
        force: bool = False,
        prune: bool = True,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> IndexReport:
        """Index ``input_dir`` (or explicit ``files``) incrementally.

        Only new/changed documents are parsed, chunked, embedded and stored;
        unchanged files are skipped via a SHA-1 manifest.  ``progress`` receives
        small dict events (``start`` / ``file`` / ``file_done`` / ``done``) so a
        caller can drive a progress bar.

        Only one indexing process may run at a time; a second one (for example
        the web UI while the CLI is indexing) fails fast instead of corrupting
        the index.
        """
        from bilingual_rag.locking import FileLock, LockBusy

        try:
            with FileLock(self.settings.data_dir / ".index.lock").acquire(blocking=False):
                return self._index_locked(
                    files=files, rebuild=rebuild, force=force, prune=prune,
                    progress=progress,
                )
        except LockBusy as exc:
            raise RuntimeError(
                "另一个进程正在建立索引（例如网页上点了「重建索引」），请稍后再试。 "
                "Another process is indexing right now; retry in a moment."
            ) from exc

    def plan(
        self,
        files: Optional[Sequence[Path]] = None,
        *,
        rebuild: bool = False,
        force: bool = False,
    ) -> List[Dict[str, Any]]:
        """Describe what ``index`` would do, without writing anything."""
        if files:
            paths = [Path(p) for p in files]
        else:
            paths = iter_input_files(self.settings.input_dir, self.settings.supported_suffixes)
        present = set(self.store.stats().get("by_source", {}))
        planned: List[Dict[str, Any]] = []
        for path in paths:
            source = self._source_name(path)
            try:
                sha1 = file_sha1(path)
            except OSError as exc:  # pragma: no cover - unreadable file
                planned.append({"source": source, "action": "error", "reason": str(exc)})
                continue
            entry = self.store.manifest.entries.get(source)
            if rebuild or force:
                action = "forced"
            elif entry is None:
                action = "new"
            elif entry.get("sha1") != sha1:
                action = "changed"
            elif source not in present:
                action = "missing_chunks"
            else:
                action = "unchanged"
            planned.append({
                "source": source,
                "action": action,
                "size": path.stat().st_size,
                "chunks_in_store": self.store.stats().get("by_source", {}).get(source, 0),
                "sha1": sha1[:12],
            })
        return planned

    def _index_locked(
        self,
        files: Optional[Sequence[Path]] = None,
        *,
        rebuild: bool = False,
        force: bool = False,
        prune: bool = True,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> IndexReport:
        started = time.perf_counter()
        report = IndexReport()

        def emit(event: Dict[str, Any]) -> None:
            if progress is None:
                return
            try:
                progress(event)
            except Exception:  # pragma: no cover - never let UI callbacks break indexing
                logger.debug("progress callback failed", exc_info=True)

        if rebuild:
            logger.warning("rebuild requested: dropping existing collection")
            from bilingual_rag.vectorstore import open_store

            self.store = open_store(self.settings, self.embeddings, allow_mismatch=True)
            self.store.reset()
            self.retriever.store = self.store
            self._bm25_cache.clear()
            self._bm25 = None
            self._answer_cache.clear()
            force = True

        if files:
            paths = [Path(p) for p in files]
            full_scan = False
        else:
            paths = iter_input_files(self.settings.input_dir, self.settings.supported_suffixes)
            full_scan = True

        if not paths:
            logger.warning("no supported documents found under %s", self.settings.input_dir)
            report.total_chunks = self.store.count()
            report.elapsed_s = time.perf_counter() - started
            emit({"phase": "done", "report": report.as_dict()})
            return report

        splitter = BilingualSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            min_chunk_tokens=self.settings.min_chunk_tokens,
            max_chunk_chars=self.settings.max_chunk_chars,
            add_context_header=self.settings.add_context_header,
        )

        discovered: set = set()
        aggregate = ChunkStats()
        load_stats = LoadStats()
        # Chunks that actually exist in the store: a manifest entry whose chunks
        # disappeared (interrupted write, manual file deletion) must be rebuilt.
        present_sources = set(self.store.stats().get("by_source", {}))
        total = len(paths)
        emit({"phase": "start", "total": total, "rebuild": rebuild, "force": force})

        for position, path in enumerate(paths, start=1):
            source = self._source_name(path)
            discovered.add(source)
            try:
                sha1 = file_sha1(path)
            except OSError as exc:
                logger.error("cannot read %s: %s", path, exc)
                report.skipped_files.append(str(path))
                emit({"phase": "file", "index": position, "total": total,
                      "source": source, "action": "error"})
                continue

            fresh = self.store.manifest.is_fresh(source, sha1)
            if not force and source in present_sources and fresh:
                report.files_skipped += 1
                report.per_file.append({"source": source, "action": "unchanged", "chunks": 0})
                emit({"phase": "file", "index": position, "total": total,
                      "source": source, "action": "unchanged"})
                continue

            action = "forced" if force else ("missing_chunks" if (fresh and source not in present_sources) else "index")
            if fresh and source not in present_sources:
                logger.warning("chunks for %s are missing from the store, re-indexing", source)

            emit({"phase": "file", "index": position, "total": total,
                  "source": source, "action": action})
            logger.info("indexing %s", source)
            documents, stats = load_paths(
                [path], root=self.settings.input_dir, settings=self.settings
            )
            load_stats.merge(stats)
            report.skipped_files.extend(stats.skipped_files)
            report.ocr_pages += stats.ocr_pages
            if not documents:
                reason = stats.no_text[0]["reason"] if stats.no_text else "no extractable text"
                logger.warning("no text extracted from %s (%s)", source, reason)
                report.no_text_files.append({"source": source, "reason": reason})
                report.files_skipped += 1
                report.per_file.append({"source": source, "action": "no_text", "chunks": 0})
                emit({"phase": "file_done", "source": source, "action": "no_text",
                      "reason": reason, "chunks_added": 0})
                continue

            chunks, chunk_stats = splitter.split_documents(documents)
            self._merge_chunk_stats(aggregate, chunk_stats)
            removed = self.store.delete_source(source)
            report.chunks_deleted += removed
            added = self.store.add_documents(chunks)
            report.chunks_added += added
            report.files_indexed += 1
            report.documents.append(source)
            report.per_file.append({"source": source, "action": "indexed", "chunks": added})

            doc_id = str(documents[0].metadata.get("doc_id", ""))
            size = path.stat().st_size
            self.store.manifest.set(source, sha1, added, doc_id, size)
            emit({"phase": "file_done", "source": source, "action": "indexed",
                  "chunks_added": added, "chunks_deleted": removed,
                  "ocr_pages": stats.ocr_pages})

        if full_scan and prune:
            for source in list(self.store.manifest.entries):
                if source in discovered:
                    continue
                logger.info("removing stale document %s", source)
                report.chunks_deleted += self.store.delete_source(source)
                self.store.manifest.drop(source)
                report.files_removed += 1

        self.store.manifest.save()
        self.store.meta.chunk_size = self.settings.chunk_size
        self.store.meta.chunk_overlap = self.settings.chunk_overlap
        self.store.save_meta()
        self._answer_cache.clear()

        if report.chunks_added or report.chunks_deleted or self._bm25 is None:
            self._rebuild_bm25(force=True)

        report.total_chunks = self.store.count()
        report.elapsed_s = time.perf_counter() - started
        report.chunk_stats = aggregate.as_dict()
        report.skipped_files.extend(load_stats.skipped_files)
        logger.info("indexing finished in %.1fs", report.elapsed_s)
        emit({"phase": "done", "report": report.as_dict()})
        return report

    @staticmethod
    def _merge_chunk_stats(target: ChunkStats, other: ChunkStats) -> None:
        target.input_documents += other.input_documents
        target.chunks += other.chunks
        target.merged += other.merged
        target.dropped_duplicates += other.dropped_duplicates
        target.dropped_short += other.dropped_short
        target.total_tokens += other.total_tokens
        target.avg_tokens = (
            target.total_tokens / target.chunks if target.chunks else 0.0
        )

    def _source_name(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.settings.input_dir.resolve()).as_posix()
        except ValueError:
            return path.name

    # ------------------------------------------------------------------ bm25
    def _index_signature(self) -> str:
        return f"{self.settings.collection}:{self.store.count()}:{self.store.meta.updated_at:.3f}"

    def _rebuild_bm25(self, force: bool = False) -> Optional[BM25Index]:
        if not self.settings.use_bm25:
            return None
        if self._bm25 is not None and not force:
            return self._bm25
        signature = self._index_signature()
        if not force:
            cached = self._bm25_cache.load(signature)
            if cached is not None:
                self._bm25 = cached
                self.retriever.attach_bm25(cached)
                return cached
        documents = self.store.get_all()
        if not documents:
            self._bm25 = None
            self.retriever.attach_bm25(None)
            return None
        logger.info("building BM25 index over %d chunks", len(documents))
        self._bm25 = BM25Index(documents)
        self._bm25_cache.save(signature, self._bm25)
        self.retriever.attach_bm25(self._bm25)
        return self._bm25

    def ensure_ready(self) -> None:
        """Lazily warm the BM25 index (called by CLI/API before first query)."""
        if self.store.count() == 0:
            logger.warning("vector store is empty — run: python -m bilingual_rag.cli index")
            return
        self._rebuild_bm25()

    # --------------------------------------------------------------- retrieval
    def search(
        self,
        query: str,
        k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
        *,
        lang: Optional[str] = None,
        expand_neighbors: bool = True,
    ) -> List[SearchHit]:
        self.ensure_ready()
        query = normalize_query(query)
        where = self._merge_where(where, lang)
        chunks = self.retriever.retrieve(
            query, k=k, where=where, expand_neighbors=expand_neighbors
        )
        return [
            SearchHit(
                score=chunk.score,
                source=str(chunk.metadata.get("source", "")),
                page=int(chunk.metadata.get("page", 0) or 0),
                section=str(chunk.metadata.get("section", "")),
                lang=str(chunk.metadata.get("lang", "")),
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                neighbor=chunk.neighbor,
            )
            for chunk in chunks
        ]

    @staticmethod
    def _merge_where(where: Optional[Dict[str, Any]], lang: Optional[str]) -> Optional[Dict[str, Any]]:
        if not lang:
            return where
        if not where:
            return {"lang": lang}
        return {"$and": [where, {"lang": lang}]}

    # ------------------------------------------------------------------- ask
    def ask(
        self,
        question: str,
        k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
        *,
        lang: Optional[str] = None,
        history: Optional[Sequence[Dict[str, str]]] = None,
        use_cache: bool = True,
    ) -> Answer:
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")

        cache_key = self._cache_key(question, k, where, lang, history)
        if use_cache and cache_key in self._answer_cache:
            cached = self._answer_cache[cache_key]
            self._answer_cache.move_to_end(cache_key)
            return Answer(**{**cached.__dict__, "cached": True})

        query = normalize_query(question)
        rewritten = None
        if history and self.llm is not None:
            rewritten = self._condense_question(question, history)
            if rewritten:
                query = normalize_query(rewritten) or query

        merged_where = self._merge_where(where, lang)
        deep = self._should_deep(query)
        enum_result = None
        retrieval_started = time.perf_counter()
        if self._enum_enabled() and is_enumeration_question(query):
            enum_result = self._prepare_enumeration(query, k, merged_where)
        if enum_result is not None:
            chunks, groups, stage_timings, occurrences, term, items = enum_result
            sub_queries = list(groups)
            deep = False
        elif deep:
            chunks, groups, stage_timings, occurrences = self._prepare_deep(
                query, k, merged_where
            )
            sub_queries = list(groups)
        else:
            chunks, sub_queries, stage_timings = self._prepare_chunks(query, k, merged_where)
            groups = {}
            occurrences = []
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        chunks = self._clamp_chunks(chunks, merged_where)

        top_score = max((chunk.score for chunk in chunks), default=0.0)
        if not chunks or top_score < self.settings.min_score:
            generation_started = time.perf_counter()
            text, mode, usage = self._answer_without_evidence(question)
            answer = Answer(
                question=question,
                text=text,
                lang=detect_language(question),
                mode=mode,
                retrieval_ms=retrieval_ms,
                generation_ms=(time.perf_counter() - generation_started) * 1000,
                total_ms=(time.perf_counter() - started) * 1000,
                usage=usage,
                rewritten_question=rewritten,
                sub_queries=sub_queries,
                stage_timings=stage_timings,
            )
            self._remember(cache_key, answer, use_cache)
            return answer

        budget = self.settings.max_context_chars
        if enum_result is not None:
            budget = max(budget, 32000)  # every extracted item needs its evidence passage
        if deep:
            budget = max(budget, 12000)  # aggregation needs more evidence in context
        used_chunks, context = select_context_chunks(chunks, budget)

        generation_started = time.perf_counter()
        usage: Dict[str, Any] = {}
        if self.llm is not None:
            if enum_result is not None:
                text, usage = self._generate_enum(context, question, term, items, used_chunks)
                mode = "llm_enum"
            elif deep:
                citation_of = {
                    (chunk.chunk_id or chunk.text[:80]): position
                    for position, chunk in enumerate(used_chunks, start=1)
                }
                timeline_text = render_timeline(occurrences, citation_of) if occurrences else ""
                text, usage = self._generate_deep(
                    context,
                    question,
                    self._render_groups(used_chunks, groups),
                    timeline_text,
                )
                mode = "llm_deep"
            else:
                text, usage = self._generate(context, question)
                mode = "llm"
            if not text.strip():  # endpoint hiccup -> still return something useful
                text = self._extractive_answer(question, used_chunks)
                mode = "extractive"
        else:
            text = self._extractive_answer(question, used_chunks)
            mode = "extractive"

        if (
            self.settings.grounded_only
            and mode in ("llm", "llm_deep", "llm_enum")
            and not _has_citation(text)
            and len(text.strip()) < 80
        ):
            # A short answer without a single citation is usually a model echo of
            # the question (or a truncated sentence) — refuse instead of showing it.
            logger.info("answer without citations or evidence, returning refusal")
            text = self._insufficient_text(question)
            mode = "insufficient"
        generation_ms = (time.perf_counter() - generation_started) * 1000

        answer = Answer(
            question=question,
            text=text,
            citations=self._citations(text, used_chunks),
            contexts=[self._chunk_record(chunk) for chunk in used_chunks],
            lang=detect_language(question),
            mode=mode,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=(time.perf_counter() - started) * 1000,
            usage=usage,
            rewritten_question=rewritten,
            sub_queries=sub_queries,
            stage_timings=stage_timings,
        )
        self._remember(cache_key, answer, use_cache)
        return answer

    def stream_answer(
        self,
        question: str,
        k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
        *,
        lang: Optional[str] = None,
        history: Optional[Sequence[Dict[str, str]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yield SSE-friendly events: ``citations`` -> ``token``* -> ``done``."""
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")

        query = normalize_query(question)
        if history and self.llm is not None:
            query = normalize_query(self._condense_question(question, history)) or query

        merged_where = self._merge_where(where, lang)
        deep = self._should_deep(query)
        enum_result = None
        if self._enum_enabled() and is_enumeration_question(query):
            enum_result = self._prepare_enumeration(query, k, merged_where)
        if enum_result is not None:
            chunks, groups, _stage, occurrences, term, items = enum_result
            sub_queries = list(groups)
            deep = False
        elif deep:
            chunks, groups, _stage, occurrences = self._prepare_deep(query, k, merged_where)
            sub_queries = list(groups)
        else:
            chunks, sub_queries, _stage = self._prepare_chunks(query, k, merged_where)
            groups = {}
            occurrences = []

        chunks = self._clamp_chunks(chunks, merged_where)

        budget = self.settings.max_context_chars
        if enum_result is not None:
            budget = max(budget, 32000)
        if deep:
            budget = max(budget, 12000)
        used_chunks, context = select_context_chunks(chunks, budget)
        yield {
            "type": "citations",
            "contexts": [self._chunk_record(c) for c in used_chunks],
            "sub_queries": sub_queries,
        }

        top_score = max((chunk.score for chunk in chunks), default=0.0)
        if not chunks or top_score < self.settings.min_score:
            text, mode, _usage = self._answer_without_evidence(question)
            yield {"type": "token", "text": text}
            yield {
                "type": "done",
                "text": text,
                "mode": mode,
                "citations": [],
                "timings_ms": {"total": (time.perf_counter() - started) * 1000},
            }
            return

        if self.llm is None:
            text = self._extractive_answer(question, used_chunks)
            yield {"type": "token", "text": text}
            yield {
                "type": "done",
                "text": text,
                "mode": "extractive",
                "citations": [c.as_dict() for c in self._citations(text, used_chunks)],
                "timings_ms": {"total": (time.perf_counter() - started) * 1000},
            }
            return

        from langchain_core.output_parsers import StrOutputParser

        bind_kwargs: Dict[str, Any] = {"max_tokens": max(2048, self.settings.llm_max_tokens)}
        thinking = (self.settings.thinking or "auto").lower()
        if "deepseek" in (self.settings.llm_model or "").lower():
            enabled = thinking in ("auto", "on")
            bind_kwargs["extra_body"] = {
                "thinking": {"type": "enabled" if enabled else "disabled"}
            }

        if enum_result is not None:
            chain = self._enum_prompt | self.llm.bind(**bind_kwargs) | StrOutputParser()
            chain_inputs = {
                "term": term,
                "items": self._items_with_citations(items, used_chunks),
                "context": context,
                "question": question,
            }
            stream_mode = "llm_enum"
        elif deep:
            chain = self._deep_prompt | self.llm.bind(**bind_kwargs) | StrOutputParser()
            citation_of = {
                (chunk.chunk_id or chunk.text[:80]): position
                for position, chunk in enumerate(used_chunks, start=1)
            }
            timeline_text = render_timeline(occurrences, citation_of) if occurrences else ""
            chain_inputs = {
                "context": context,
                "question": question,
                "groups": self._render_groups(used_chunks, groups),
                "timeline": timeline_text or "（无 / none）",
            }
            stream_mode = "llm_deep"
        else:
            chain = self._rag_prompt | self.llm | StrOutputParser()
            chain_inputs = {"context": context, "question": question}
            stream_mode = "llm"

        pieces: List[str] = []
        try:
            for delta in chain.stream(chain_inputs):
                if not delta:
                    continue
                pieces.append(delta)
                yield {"type": "token", "text": delta}
        except Exception as exc:  # pragma: no cover - network issues
            logger.error("streaming generation failed: %s", exc)
            fallback = self._extractive_answer(question, used_chunks)
            pieces = [fallback]
            yield {"type": "token", "text": fallback}
            stream_mode = "extractive"

        text = "".join(pieces)
        yield {
            "type": "done",
            "text": text,
            "mode": stream_mode,
            "citations": [c.as_dict() for c in self._citations(text, used_chunks)],
            "sub_queries": sub_queries,
            "timings_ms": {"total": (time.perf_counter() - started) * 1000},
        }

    def _clamp_chunks(self, chunks: Sequence[ScoredChunk], where: Optional[Dict[str, Any]]) -> List[ScoredChunk]:
        """Drop anything outside the file filter, whatever path produced it.

        Retrieval already passes ``where`` to both the dense and BM25 branches, but
        auxiliary paths (timeline evidence, neighbour windows, enumeration scans) can
        add chunks of their own.  This is the final guarantee that a UI file filter is
        never violated in the citation list.
        """
        allowed = sources_in_where(where)
        if allowed is None:
            return list(chunks)
        return [
            chunk for chunk in chunks
            if str(chunk.metadata.get("source", "")) in allowed
        ]

    # ---------------------------------------------------------- narrative index
    _TIMELINE_HINTS = (
        "顺序", "先后", "时间线", "第一次", "初次", "首次", "先认识", "先遇到",
        "相识", "先见", "出场顺序", "order", "first meet", "timeline",
    )

    def _is_timeline_question(self, question: str) -> bool:
        lowered = (question or "").lower()
        return any(hint in lowered for hint in self._TIMELINE_HINTS)

    def _is_list_question(self, question: str) -> bool:
        lowered = (question or "").lower()
        hints = ("有哪些", "哪些", "谁", "名单", "列出", "都有", "哪几",
                 "which", "who", "list", "all the")
        return any(hint in lowered for hint in hints)

    def _filter_discovered(self, question: str, names: Sequence[str]) -> List[str]:
        """Ask the model which discovered names match the question (e.g. only women)."""
        if not names:
            return []
        try:
            from langchain_core.output_parsers import StrOutputParser

            model = self.llm.bind(
                max_tokens=512, temperature=0.0,
                extra_body={"thinking": {"type": "disabled"}},
            )
            chain = self._entity_prompt | model | StrOutputParser()
            raw = chain.invoke({
                "question": question,
                "candidates": "、".join(names),
            })
            kept = [name for name in _parse_str_list(raw) if name in names]
            return kept[:12] or list(names[:12])
        except Exception as exc:  # pragma: no cover - network/model issues
            logger.warning("entity filtering failed: %s", exc)
            return list(names[:12])

    def _question_subject(self, question: str) -> Optional[str]:
        """Best guess at the protagonist (first person name in the question)."""
        try:
            import jieba.posseg as pseg

            for word, flag in pseg.cut(question or ""):
                if flag.startswith("nr") and len(word) >= 2:
                    return word
        except Exception:  # pragma: no cover - jieba issues
            pass
        return None

    def _narrative_index(self, sources: Optional[Sequence[str]] = None) -> NarrativeIndex:
        count = self.store.count()
        key = frozenset(sources or ())
        if (
            self._narrative is not None
            and count == self._narrative_count
            and self._narrative_sources == key
        ):
            return self._narrative
        logger.info("building narrative index over %d chunks (%d sources)",
                    count, len(key) or 0)
        self._narrative = NarrativeIndex.build(self.store.get_all(), sources=key or None)
        self._narrative_count = count
        self._narrative_sources = key
        return self._narrative

    # ------------------------------------------------------------ enumeration
    def _enum_enabled(self) -> bool:
        return (self.settings.enumeration or "auto").lower() != "off" and self.llm is not None

    def _prepare_enumeration(
        self,
        query: str,
        k: Optional[int],
        where: Optional[Dict[str, Any]],
    ) -> Optional[Tuple[List[ScoredChunk], Dict[str, List[ScoredChunk]], Dict[str, float],
                        List[Any], str, List[str]]]:
        """Scan the corpus for the topic term and extract the full item list."""
        self.ensure_ready()
        timings: Dict[str, float] = {"scan_ms": 0.0, "extract_ms": 0.0}

        plan = self._expand_plan(query)
        term = question_term(query)
        if not term and plan.get("entities"):
            first = plan["entities"][0]
            term = str(first.get("name") if isinstance(first, dict) else first) or ""
        if not term:
            return None

        started = time.perf_counter()
        # honour the file/lang filter: scanning the whole library here was leaking
        # citations from files the user had excluded in the UI.
        documents = self.store.get_all(where=where)
        docs = scan_term_chunks(documents, term, limit=int(self.settings.enum_scan_limit))
        timings["scan_ms"] = (time.perf_counter() - started) * 1000
        if not docs:
            return None

        started = time.perf_counter()
        items = self._extract_items(term, docs)
        canonical = self._enum_canonical(term)
        if canonical:
            items = canonical + [name for name in items if name not in canonical]
        mined = mine_quoted_items(documents)
        if mined:
            for name in self._filter_enum_candidates(term, mined):
                if name not in items:
                    items.append(name)
        scanned = {self._doc_key(doc) for doc in docs}
        # crawl: passages that name a discovered item but never repeat the topic term
        for _ in range(2):
            if not items:
                break
            extra = []
            for doc in documents:
                if self._doc_key(doc) in scanned:
                    continue
                if any(item in doc.page_content for item in items):
                    extra.append(doc)
                    if len(extra) >= 60:
                        break
            if not extra:
                break
            extra.sort(key=lambda doc: (
                str(doc.metadata.get("source", "")),
                int(doc.metadata.get("page", 0) or 0),
                int(doc.metadata.get("chunk_index", 0) or 0),
            ))
            before = set(items)
            for name in self._extract_items(term, extra):
                if name not in before:
                    items.append(name)
            scanned.update(self._doc_key(doc) for doc in extra)
            docs.extend(extra)
            if set(items) == before:
                break
        timings["extract_ms"] = (time.perf_counter() - started) * 1000
        if not items:
            return None
        items = first_seen_order(items, docs)

        chunks: List[ScoredChunk] = []
        seen: set = set()

        # one evidence chunk per item, so every corpus-confirmed name can be cited
        evidence: Dict[str, Any] = {}
        for doc in documents:
            text = doc.page_content
            for item in items:
                if item not in evidence and item in text:
                    evidence[item] = doc
            if len(evidence) == len(items):
                break

        # keep the list to the implied size: canonical order first, then corpus-backed
        count = self._enum_count(term)
        if count:
            if canonical:
                items = list(canonical[:count])
                for name in [name for name in evidence if name not in items]:
                    if len(items) >= count:
                        break
                    items.append(name)
            else:
                backed = [item for item in items if item in evidence]
                rest = [item for item in items if item not in evidence]
                items = (backed + rest)[:count]

        ordered_evidence = [evidence[item] for item in items if item in evidence]
        ordered_evidence.sort(key=lambda doc: (
            str(doc.metadata.get("source", "")),
            int(doc.metadata.get("page", 0) or 0),
            int(doc.metadata.get("chunk_index", 0) or 0),
        ))

        for doc in list(ordered_evidence) + list(docs):
            key = str(doc.metadata.get("chunk_id", "")) or doc.page_content[:80]
            if key in seen:
                continue
            seen.add(key)
            chunks.append(
                ScoredChunk(document=doc, score=1.0, vector_score=0.0,
                            bm25_score=0.0, neighbor=False)
            )
        groups = {f"{term} 候选片段": chunks}
        logger.info("enumeration %r: %d chunks -> %d items", term, len(chunks), len(items))
        return chunks, groups, timings, [], term, items

    def _enum_canonical(self, term: str) -> List[str]:
        """Ask the model for the canonical full list of the topic."""
        try:
            from langchain_core.output_parsers import StrOutputParser

            model = self.llm.bind(
                max_tokens=512, temperature=0.0,
                extra_body={"thinking": {"type": "disabled"}},
            )
            chain = self._enum_canonical_prompt | model | StrOutputParser()
            raw = chain.invoke({"term": term})
            names = [name.strip() for name in _parse_str_list(raw)]
            return [name for name in names if 2 <= len(name) <= 20][:30]
        except Exception as exc:  # pragma: no cover - network issues
            logger.warning("canonical enumeration failed: %s", exc)
            return []

    def _filter_enum_candidates(self, term: str, candidates: Sequence[str]) -> List[str]:
        """Keep only the quoted candidates that really belong to ``term``."""
        if not candidates:
            return []
        limit = self._enum_count(term)
        try:
            from langchain_core.output_parsers import StrOutputParser

            model = self.llm.bind(
                max_tokens=512, temperature=0.0,
                extra_body={"thinking": {"type": "disabled"}},
            )
            chain = self._enum_filter_prompt | model | StrOutputParser()
            kept: List[str] = []
            group_size = 150
            for start in range(0, min(len(candidates), 600), group_size):
                group = list(candidates[start:start + group_size])
                raw = chain.invoke({
                    "term": term,
                    "candidates": "、".join(group),
                    "limit": limit or 20,
                })
                for name in _parse_str_list(raw):
                    if name in group and name not in kept:
                        kept.append(name)
            return kept
        except Exception as exc:  # pragma: no cover - network issues
            logger.warning("enumeration candidate filtering failed: %s", exc)
            return []

    @staticmethod
    def _enum_count(term: str) -> int:
        """Infer a fixed count from the term, e.g. 降龙十八掌 -> 18."""
        from bilingual_rag.timeline import cn_to_int

        match = re.search(r"([一二三四五六七八九十百]{2,4})", term or "")
        if match:
            value = cn_to_int(match.group(1))
            if 2 <= value <= 200:
                return value
        return 0

    @staticmethod
    def _doc_key(doc: Any) -> str:
        return str(doc.metadata.get("chunk_id", "")) or doc.page_content[:80]

    def _extract_items(self, term: str, docs: Sequence[Any]) -> List[str]:
        from langchain_core.output_parsers import StrOutputParser

        model = self.llm.bind(
            max_tokens=512, temperature=0.0,
            extra_body={"thinking": {"type": "disabled"}},
        )
        chain = self._enum_extract_prompt | model | StrOutputParser()
        batch = 6
        max_batches = max(1, int(self.settings.enum_max_batches))
        items: List[str] = []
        seen: set = set()
        for start in range(0, min(len(docs), batch * max_batches), batch):
            group = docs[start:start + batch]
            passages = "\n\n".join(
                f"[{position}] {doc.page_content[:1500]}"
                for position, doc in enumerate(group, start=1)
            )
            try:
                raw = chain.invoke({"term": term, "passages": passages})
            except Exception as exc:  # pragma: no cover - network issues
                logger.warning("enumeration extraction failed: %s", exc)
                break
            for name in _parse_str_list(raw):
                name = name.strip()
                if 2 <= len(name) <= 20 and name not in seen:
                    seen.add(name)
                    items.append(name)
        return items

    @staticmethod
    def _items_with_citations(
        items: Sequence[str], used_chunks: Sequence[ScoredChunk]
    ) -> str:
        lines: List[str] = []
        for item in items:
            mark = next(
                (position for position, chunk in enumerate(used_chunks, start=1)
                 if item in chunk.text),
                None,
            )
            lines.append(f"- {item}" + (f" [{mark}]" if mark else ""))
        return "\n".join(lines)

    def _generate_enum(
        self,
        context: str,
        question: str,
        term: str,
        items: Sequence[str],
        used_chunks: Sequence[ScoredChunk],
    ) -> Tuple[str, Dict[str, Any]]:
        from langchain_core.output_parsers import StrOutputParser

        bind_kwargs: Dict[str, Any] = {"max_tokens": max(2048, self.settings.llm_max_tokens)}
        thinking = (self.settings.thinking or "auto").lower()
        if "deepseek" in (self.settings.llm_model or "").lower():
            enabled = thinking in ("auto", "on")
            bind_kwargs["extra_body"] = {
                "thinking": {"type": "enabled" if enabled else "disabled"}
            }
        try:
            model = self.llm.bind(**bind_kwargs)
            message = (self._enum_prompt | model).invoke({
                "term": term,
                "items": self._items_with_citations(items, used_chunks),
                "context": context,
                "question": question,
            })
            text = StrOutputParser().invoke(message)
            return text.strip(), _extract_usage(message)
        except Exception as exc:  # pragma: no cover - network issues
            logger.error("enumeration generation failed: %s", exc)
            return self._generate(context, question)

    # --------------------------------------------------------- deep retrieval
    _AGGREGATION_HINTS = (
        "顺序", "先后", "排序", "依次", "分别", "各自", "每个", "各个", "逐一",
        "有哪些", "都有谁", "哪几", "几个", "列表", "列出", "对比", "比较",
        "order", "sequence", "first", "list all", "each", "compare", "which came",
        "before", "after", "rank",
    )

    def _is_aggregation(self, question: str) -> bool:
        lowered = (question or "").lower()
        return any(hint in lowered for hint in self._AGGREGATION_HINTS)

    def _should_deep(self, query: str) -> bool:
        mode = (self.settings.agentic_retrieval or "auto").lower()
        if mode == "off" or self.llm is None:
            return False
        if mode == "on":
            return True
        expanded = self._expand_queries(query)  # cached from the normal path
        return bool(expanded) and self._is_aggregation(query)

    def _prepare_deep(
        self,
        query: str,
        k: Optional[int],
        where: Optional[Dict[str, Any]],
    ) -> Tuple[List[ScoredChunk], Dict[str, List[ScoredChunk]], Dict[str, float], List[Any]]:
        """Per-sub-question retrieval so every entity gets evidence in the context."""
        k = k or self.settings.top_k
        self.ensure_ready()
        timings: Dict[str, float] = {"expansion_ms": 0.0, "search_ms": 0.0, "rerank_ms": 0.0}

        started = time.perf_counter()
        plan = self._expand_plan(query)
        queries = plan.get("queries") or [query]
        timings["expansion_ms"] = (time.perf_counter() - started) * 1000

        per_entity = max(1, min(4, int(self.settings.per_entity_k)))
        groups: Dict[str, List[ScoredChunk]] = {}
        chunks: List[ScoredChunk] = []
        seen: set = set()

        started = time.perf_counter()
        for sub_query in queries[:10]:
            results = self.retriever.retrieve(
                sub_query, k=per_entity, where=where, expand_neighbors=False
            )
            groups[sub_query] = results
            for chunk in results:
                key = chunk.chunk_id or chunk.text[:80]
                if key in seen:
                    continue
                seen.add(key)
                chunks.append(chunk)
        # fill the remaining budget with the fused result of the original question
        for chunk in self.retriever.retrieve(
            query, k=k, where=where, expand_neighbors=False
        ):
            key = chunk.chunk_id or chunk.text[:80]
            if key in seen:
                continue
            seen.add(key)
            chunks.append(chunk)

        # corpus-derived timeline (chapter numbers + first appearance)
        occurrences: List[Any] = []
        if self.settings.timeline_mode != "off" and self._is_timeline_question(query):
            try:
                retrieved = {
                    str(chunk.metadata.get("source", "")) for chunk in chunks
                    if chunk.metadata.get("source")
                }
                all_sources = set(self.store.stats().get("by_source", {}))
                # cover every volume of the retrieved book(s): restricting to the exact
                # files that were retrieved would hide an early meeting that lives in a
                # volume the retriever did not return (e.g. 郭芙 in 神雕侠侣(一)).
                scoped = sources_for_books(retrieved, all_sources) or sorted(retrieved)
                allowed = sources_in_where(where)
                if allowed is not None:
                    # never let timeline evidence escape the user's file filter
                    scoped = [source for source in scoped if source in allowed]
                index = self._narrative_index(scoped)
                entities = plan.get("entities") or []
                subject = self._question_subject(query)
                if not subject:
                    # fall back to the entity that literally appears in the question
                    for item in entities:
                        name = str(item.get("name") if isinstance(item, dict) else item).strip()
                        if name and name in query:
                            subject = name
                            break
                list_like = subject and (
                    self._is_list_question(query) or self._is_timeline_question(query)
                )
                entities = resolve_entity_aliases(index, entities, subject=subject)
                discovery = (self.settings.entity_discovery or "auto").lower()
                # "auto" only supplements when the planner's list is suspiciously short:
                # jieba NER misses some names and adds minor ones, so a full scan is an
                # opt-in (`entity_discovery: on`), not the default.
                should_discover = (
                    discovery == "on"
                    or (
                        discovery == "auto"
                        and len(entities) < 3
                        and len(index.documents) <= 8000
                    )
                )
                if list_like and should_discover:
                    # complete the list from the corpus, not from the model's memory
                    cache_key = (subject, tuple(scoped))
                    discovered = self._discovery_cache.get(cache_key)
                    if discovered is None:
                        discovered = discover_entities(index.documents, subject)
                        if discovered and self.llm is not None and len(discovered) > 4:
                            discovered = self._filter_discovered(query, discovered)
                        self._discovery_cache[cache_key] = discovered
                    known = {item["name"] for item in entities}
                    for item in entities:
                        known.update(item.get("aliases") or [])
                    for name in discovered:
                        if name in known or any(name in k or k in name for k in known):
                            continue
                        entities.append({"name": name, "aliases": [], "titles": []})
                occurrences = (
                    index.timeline_entities(
                        entities,
                        subject=subject,
                        meeting=self.settings.timeline_meeting,
                    )
                    if entities else []
                )
                names = [str(item.get("name") if isinstance(item, dict) else item)
                         for item in entities]
                if not entities:
                    names = extract_candidates(queries, index)
                    occurrences = index.timeline(names) if names else []
                if occurrences:
                    priority: List[ScoredChunk] = []
                    for item in occurrences:
                        key = item.chunk_id or item.document.page_content[:80]
                        if key in seen:
                            continue
                        seen.add(key)
                        priority.append(
                            ScoredChunk(document=item.document, score=0.5, vector_score=0.0,
                                        bm25_score=0.0, neighbor=False)
                        )
                    # timeline evidence must survive the context budget
                    chunks = priority + chunks
                    index.annotate([chunk.document for chunk in chunks])
                    logger.info("timeline for %s: %s", names,
                                [(o.name, o.chapter) for o in occurrences])
            except Exception as exc:  # pragma: no cover - timeline is best-effort
                logger.warning("timeline derivation failed: %s", exc)

        timings["search_ms"] = (time.perf_counter() - started) * 1000
        logger.info("deep retrieval: %d sub-queries -> %d chunks", len(groups), len(chunks))
        return chunks, groups, timings, occurrences

    @staticmethod
    def _render_groups(used_chunks: Sequence[ScoredChunk],
                       groups: Dict[str, List[ScoredChunk]]) -> str:
        index_of = {
            (chunk.chunk_id or chunk.text[:80]): position
            for position, chunk in enumerate(used_chunks, start=1)
        }
        lines: List[str] = []
        for sub_query, items in groups.items():
            marks = []
            for chunk in items:
                key = chunk.chunk_id or chunk.text[:80]
                if key in index_of:
                    marks.append(f"[{index_of[key]}]")
            lines.append(f"- {sub_query} → {' '.join(marks) if marks else '（未检索到）'}")
        return "\n".join(lines)

    def _generate_deep(
        self, context: str, question: str, groups_text: str, timeline_text: str = ""
    ) -> Tuple[str, Dict[str, Any]]:
        """Aggregation answer: optionally enables DeepSeek thinking for the call."""
        from langchain_core.output_parsers import StrOutputParser

        model = self.llm
        bind_kwargs: Dict[str, Any] = {"max_tokens": max(2048, self.settings.llm_max_tokens)}
        thinking = (self.settings.thinking or "auto").lower()
        if "deepseek" in (self.settings.llm_model or "").lower():
            if thinking in ("auto", "on"):
                bind_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            else:
                bind_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        try:
            model = self.llm.bind(**bind_kwargs)
            message = (self._deep_prompt | model).invoke({
                "context": context,
                "question": question,
                "groups": groups_text,
                "timeline": timeline_text or "（无 / none）",
            })
            text = StrOutputParser().invoke(message)
            return text.strip(), _extract_usage(message)
        except Exception as exc:  # pragma: no cover - network issues
            logger.error("deep generation failed (%s); falling back to standard prompt", exc)
            return self._generate(context, question)

    # ------------------------------------------------- retrieval orchestration
    def _prepare_chunks(
        self,
        query: str,
        k: Optional[int],
        where: Optional[Dict[str, Any]],
    ) -> Tuple[List[ScoredChunk], List[str], Dict[str, float]]:
        """Query expansion -> multi-query retrieval -> rerank -> neighbour expansion."""
        k = k or self.settings.top_k
        self.ensure_ready()
        timings: Dict[str, float] = {"expansion_ms": 0.0, "search_ms": 0.0, "rerank_ms": 0.0}

        started = time.perf_counter()
        expanded = self._expand_queries(query)
        timings["expansion_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        chunks = self._retrieve_multi([query] + expanded, k, where)
        timings["search_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        if self._rerank_mode() == "llm":
            chunks = self._rerank_chunks(query, chunks, k)
        else:
            chunks = chunks[:k]
        timings["rerank_ms"] = (time.perf_counter() - started) * 1000

        chunks = self.retriever.expand_neighbors(chunks)
        return chunks, expanded, timings

    def _retrieve_multi(
        self,
        queries: Sequence[str],
        k: int,
        where: Optional[Dict[str, Any]],
    ) -> List[ScoredChunk]:
        if len(queries) <= 1:
            return self.retriever.retrieve(
                queries[0], k=k, where=where, expand_neighbors=False
            )

        depth = max(k * 2, self.settings.rerank_candidates, 12)
        fused: Dict[str, ScoredChunk] = {}
        per_query: List[List[ScoredChunk]] = []
        for query in queries:
            results = self.retriever.retrieve(query, k=depth, where=where, expand_neighbors=False)
            per_query.append(results)
            for rank, chunk in enumerate(results):
                key = chunk.chunk_id or chunk.text[:80]
                contribution = 1.0 / (self.settings.rrf_k + rank + 1)
                existing = fused.get(key)
                if existing is None:
                    chunk.score = contribution
                    fused[key] = chunk
                else:
                    existing.score += contribution
                    existing.vector_score = max(existing.vector_score, chunk.vector_score)
                    existing.bm25_score = max(existing.bm25_score, chunk.bm25_score)

        ranked = sorted(fused.values(), key=lambda item: item.score, reverse=True)
        top = max((chunk.score for chunk in ranked), default=0.0) or 1.0
        for chunk in ranked:
            chunk.score /= top

        # Guarantee coverage: give every sub-query a small quota, otherwise a long
        # tail of generic chunks for the main question can push out the one passage
        # that answers a specific sub-question (classic aggregate-question failure).
        quota = max(1, min(2, k // max(1, len(queries))))
        selected: List[ScoredChunk] = []
        seen: set = set()
        for results in per_query:
            taken = 0
            for chunk in results:
                key = chunk.chunk_id or chunk.text[:80]
                if key in seen or key not in fused:
                    continue
                selected.append(fused[key])
                seen.add(key)
                taken += 1
                if taken >= quota:
                    break
        for chunk in ranked:
            if len(selected) >= depth:
                break
            key = chunk.chunk_id or chunk.text[:80]
            if key in seen:
                continue
            selected.append(chunk)
            seen.add(key)

        logger.debug("multi-query retrieval: %d queries -> %d unique chunks (%d quota)",
                     len(queries), len(selected), len(selected) - min(len(ranked), depth))
        return selected[:depth]

    def _expansion_enabled(self) -> bool:
        return bool(self.settings.query_expansion and self.llm is not None)

    def _rerank_mode(self) -> str:
        mode = (self.settings.rerank or "auto").lower()
        if mode == "auto":
            return "llm" if self.llm is not None else "none"
        return mode

    def _expand_plan(self, question: str) -> Dict[str, Any]:
        """LLM query planner: sub-queries plus entities (with aliases)."""
        if not self._expansion_enabled():
            return {"queries": [], "entities": []}
        if question in self._plan_cache:
            self._plan_cache.move_to_end(question)
            return self._plan_cache[question]

        count = max(1, min(10, int(self.settings.expansion_count)))
        plan: Dict[str, Any] = {"queries": [], "entities": []}
        try:
            from langchain_core.output_parsers import StrOutputParser

            model = self.llm.bind(
                max_tokens=512, temperature=0.0,
                extra_body={"thinking": {"type": "disabled"}},
            )
            chain = self._expansion_prompt | model | StrOutputParser()
            raw = chain.invoke({"count": count, "question": question})
            plan = _parse_expansion(raw, count)
        except Exception as exc:  # pragma: no cover - network/model issues
            logger.warning("query expansion failed: %s", exc)

        seen = {question.strip()}
        cleaned: List[str] = []
        for query in plan.get("queries", []):
            query = str(query).strip()
            if not query or query in seen or len(query) > 120:
                continue
            seen.add(query)
            cleaned.append(query)
            if len(cleaned) >= count:
                break
        plan["queries"] = cleaned
        if cleaned or plan.get("entities"):
            logger.debug("expansion plan: queries=%s entities=%s",
                         cleaned, plan.get("entities")[:6])

        self._plan_cache[question] = plan
        while len(self._plan_cache) > 256:
            self._plan_cache.popitem(last=False)
        return plan

    def _expand_queries(self, question: str) -> List[str]:
        if not self._expansion_enabled():
            return []
        return list(self._expand_plan(question).get("queries") or [])

    def _rerank_chunks(
        self,
        question: str,
        chunks: Sequence[ScoredChunk],
        k: int,
    ) -> List[ScoredChunk]:
        candidates = list(chunks[: max(k, self.settings.rerank_candidates)])
        if len(candidates) <= k:
            return candidates
        passages: List[str] = []
        for index, chunk in enumerate(candidates, start=1):
            body = strip_context_header(chunk.text).strip()
            meta = chunk.metadata
            location = f"{meta.get('filename') or meta.get('source') or ''} p.{meta.get('page', 0)}"
            passages.append(f"[{index}] ({location}) {body[:420]}")
        try:
            from langchain_core.output_parsers import StrOutputParser

            model = self.llm.bind(
                max_tokens=256, temperature=0.0,
                extra_body={"thinking": {"type": "disabled"}},
            )
            chain = self._rerank_prompt | model | StrOutputParser()
            raw = chain.invoke({
                "question": question,
                "count": len(candidates),
                "keep": k,
                "passages": "\n".join(passages),
            })
            order = _parse_int_list(raw)
        except Exception as exc:  # pragma: no cover - network/model issues
            logger.warning("LLM rerank failed: %s", exc)
            return candidates[:k]

        kept: List[ScoredChunk] = []
        seen: set = set()
        for index in order:
            if not 1 <= index <= len(candidates):
                continue
            chunk = candidates[index - 1]
            key = chunk.chunk_id or chunk.text[:80]
            if key in seen:
                continue
            seen.add(key)
            kept.append(chunk)
            if len(kept) >= k:
                break
        if not kept:
            return candidates[:k]
        logger.debug("LLM reranked %d -> %d chunks", len(candidates), len(kept))
        return kept

    # ------------------------------------------------------- answer grounding
    def _insufficient_text(self, question: str) -> str:
        if detect_language(question) == "zh":
            return (
                "资料不足：知识库中没有找到能回答该问题的内容。\n\n"
                "可能原因：相关资料尚未加入 input/（或未重建索引），或者问题与现有资料无关。\n"
                "建议：补充资料后执行增量索引，或换一种问法 / 补充关键词。"
            )
        return (
            "Insufficient evidence: the knowledge base does not contain material that "
            "answers this question.\n\n"
            "Possible reasons: the documents are not in input/ (or not indexed yet), or the "
            "question is unrelated to the corpus. Add the documents, run the incremental "
            "index, or rephrase the question."
        )

    def _answer_without_evidence(self, question: str) -> Tuple[str, str, Dict[str, Any]]:
        """Grounded mode refuses; otherwise fall back to model knowledge (labelled)."""
        if self.settings.grounded_only or self.llm is None:
            return self._insufficient_text(question), "insufficient", {}
        text, usage = self._knowledge_generate(question)
        if not text.strip():
            return self._insufficient_text(question), "insufficient", usage
        return text, "knowledge", usage

    def _knowledge_generate(self, question: str) -> Tuple[str, Dict[str, Any]]:
        try:
            from langchain_core.output_parsers import StrOutputParser

            message = (self._knowledge_prompt | self.llm).invoke({"question": question})
            text = StrOutputParser().invoke(message)
            return text.strip(), _extract_usage(message)
        except Exception as exc:  # pragma: no cover - network issues
            logger.error("knowledge fallback failed: %s", exc)
            return "", {"error": str(exc)}

    # ---------------------------------------------------------- generation bits
    def _generate(self, context: str, question: str) -> Tuple[str, Dict[str, Any]]:
        from langchain_core.output_parsers import StrOutputParser

        try:
            message = (self._rag_prompt | self.llm).invoke(
                {"context": context, "question": question}
            )
            text = StrOutputParser().invoke(message)
            usage = _extract_usage(message)
            return text.strip(), usage
        except Exception as exc:
            logger.error("LLM generation failed (%s); falling back to extractive answer", exc)
            return "", {"error": str(exc)}

    def _condense_question(self, question: str, history: Sequence[Dict[str, str]]) -> Optional[str]:
        try:
            from langchain_core.output_parsers import StrOutputParser

            chain = self._condense_prompt | self.llm | StrOutputParser()
            rewritten = chain.invoke(
                {"history": render_history(history), "question": question}
            ).strip()
            return rewritten or None
        except Exception as exc:  # pragma: no cover
            logger.warning("question rewriting failed: %s", exc)
            return None

    def _extractive_answer(self, question: str, chunks: Sequence[ScoredChunk]) -> str:
        """No-LLM fallback: best sentences from the top passages, with citations.

        Greedy selection balances three signals: overlap with the question,
        *novel* question terms the already-picked sentences do not cover yet,
        and the rank of the passage the sentence comes from.
        """
        lang = detect_language(question)
        query_tokens = tokenize(question)
        query_terms = set(query_tokens)
        candidates: List[Tuple[int, str, List[str]]] = []

        for position, chunk in enumerate(chunks[:6], start=1):
            body = strip_context_header(chunk.text)
            sentences = split_sentences(body, str(chunk.metadata.get("lang") or lang))
            for sentence in sentences:
                cleaned = sentence.strip()
                if len(cleaned) < 12:
                    continue
                tokens = tokenize(cleaned)
                if not tokens:
                    continue
                candidates.append((position, cleaned, tokens))

        picked: List[Tuple[int, str]] = []
        seen_sentences: set = set()
        covered: set = set()
        while candidates and len(picked) < 5:
            best_index = -1
            best_score = -1.0
            for index, (position, sentence, tokens) in enumerate(candidates):
                if sentence in seen_sentences:
                    continue
                overlap = lexical_overlap(query_tokens, tokens) if query_terms else 0.0
                novel = len((set(tokens) & query_terms) - covered)
                novelty = novel / len(query_terms) if query_terms else 0.0
                score = 0.55 * overlap + 0.40 * novelty + 0.05 / position
                if score > best_score:
                    best_index, best_score = index, score
            if best_index < 0 or best_score <= 0:
                break
            position, sentence, tokens = candidates.pop(best_index)
            picked.append((position, sentence))
            seen_sentences.add(sentence)
            covered |= set(tokens) & query_terms

        if not picked and chunks:
            for sentence in split_sentences(chunks[0].text)[:2]:
                picked.append((1, sentence.strip()))

        if not picked:
            return self._no_result_message(question)

        if lang == "zh":
            header = "（大模型不可用：未配置或调用失败；以下为相关原文摘录，已按相关度排序）"
            joiner = ""
        else:
            header = ("(LLM unavailable — not configured or the call failed. "
                      "Showing the most relevant source excerpts.)")
            joiner = " "
        body = joiner.join(f"{sentence} [{position}]" for position, sentence in picked)
        return f"{header}\n{joiner}{body}" if lang == "zh" else f"{header}\n{body}"

    def _no_result_message(self, question: str) -> str:
        if detect_language(question) == "zh":
            return "未在知识库中找到与问题相关的内容。请先运行索引，或换一种问法。"
        return "No relevant content was found in the knowledge base. Index your documents first."

    def _citations(self, text: str, chunks: Sequence[ScoredChunk]) -> List[Citation]:
        cited = sorted({int(m) for m in _CITATION_RE.findall(text or "")})
        indices = [i for i in cited if 1 <= i <= len(chunks)]
        if not indices:
            indices = list(range(1, min(3, len(chunks)) + 1))
        citations: List[Citation] = []
        for index in indices:
            chunk = chunks[index - 1]
            meta = chunk.metadata
            citations.append(
                Citation(
                    index=index,
                    source=str(meta.get("filename") or meta.get("source") or ""),
                    page=int(meta.get("page", 0) or 0),
                    section=str(meta.get("section", "") or ""),
                    lang=str(meta.get("lang", "")),
                    score=float(chunk.score),
                    snippet=clean_for_display(strip_context_header(chunk.text), 220),
                    chunk_id=chunk.chunk_id,
                )
            )
        return citations

    @staticmethod
    def _chunk_record(chunk: ScoredChunk) -> Dict[str, Any]:
        meta = chunk.metadata
        return {
            "chunk_id": chunk.chunk_id,
            "source": meta.get("source", ""),
            "filename": meta.get("filename", ""),
            "page": meta.get("page", 0),
            "section": meta.get("section", ""),
            "lang": meta.get("lang", ""),
            "score": round(float(chunk.score), 6),
            "neighbor": chunk.neighbor,
            "text": clean_for_display(strip_context_header(chunk.text), 600),
        }

    # ----------------------------------------------------------------- caching
    def _cache_key(
        self,
        question: str,
        k: Optional[int],
        where: Optional[Dict[str, Any]],
        lang: Optional[str],
        history: Optional[Sequence[Dict[str, str]]],
    ) -> str:
        payload = repr((question, k, where, lang, bool(history), self._index_signature()))
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def _remember(self, key: str, answer: Answer, enabled: bool) -> None:
        if not enabled or self.settings.answer_cache_size <= 0:
            return
        self._answer_cache[key] = answer
        self._answer_cache.move_to_end(key)
        while len(self._answer_cache) > self.settings.answer_cache_size:
            self._answer_cache.popitem(last=False)

    # ------------------------------------------------------------------- misc
    def stats(self) -> Dict[str, Any]:
        stats = self.store.stats()
        input_files = iter_input_files(self.settings.input_dir, self.settings.supported_suffixes)
        by_source = stats.get("by_source", {})
        unindexed = [
            self._source_name(path) for path in input_files
            if self._source_name(path) not in by_source
        ]
        stats.update({
            "bm25_chunks": len(self._bm25) if self._bm25 else 0,
            "llm": describe_llm(self.settings),
            "input_dir": str(self.settings.input_dir),
            "input_files": len(input_files),
            "unindexed_files": unindexed,
            "ocr_mode": self.settings.ocr_mode,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "top_k": self.settings.top_k,
            "fusion": self.settings.fusion,
        })
        return stats

    def reset(self) -> None:
        self.store.reset()
        self._bm25 = None
        self.retriever.attach_bm25(None)
        self._bm25_cache.clear()
        self._answer_cache.clear()

    def describe(self) -> str:
        return self.settings.describe()

    def close(self) -> None:
        self._answer_cache.clear()


def _extract_usage(message: Any) -> Dict[str, Any]:
    """Pull token usage out of a LangChain ``AIMessage`` across versions."""
    usage_metadata = getattr(message, "usage_metadata", None)
    if usage_metadata:
        return dict(usage_metadata)
    response_metadata = getattr(message, "response_metadata", None) or {}
    token_usage = response_metadata.get("token_usage") or response_metadata.get("usage")
    return dict(token_usage) if token_usage else {}
