"""Language-aware chunking.

Chinese and English need different separator sets: Chinese sentences end with
``。！？`` and are frequently wrapped mid-sentence by PDF extraction, English text
breaks on ``. ``, ``! ``, ``? ``.  ``BilingualSplitter`` picks the right separator
set per document, sizes chunks in "bilingual tokens" (1 CJK char ≈ 1 English
word ≈ 1 token), merges tiny fragments, deduplicates and attaches a breadcrumb
header used as citation context.

3、文档入库：中英双语分片：按语种选分隔符，过短合并、重复丢弃、超长截断
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from bilingual_rag.logging_utils import get_logger
from bilingual_rag.text_utils import (
    detect_language,
    normalize_text,
    token_count,
    truncate,
)

logger = get_logger("chunking")

ZH_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "”", "」", "】", "，", "、", " ", ""]
EN_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ": ", ", ", " ", ""]
MIXED_SEPARATORS = [
    "\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", "；", "; ",
    "：", ": ", "，", ", ", "、", " ", "",
]

_SENTENCE_END = ("。", "！", "？", ";", "；", ".", "\n")


def separators_for(lang: str) -> List[str]:
    if lang == "zh":
        return ZH_SEPARATORS
    if lang == "en":
        return EN_SEPARATORS
    return MIXED_SEPARATORS


@dataclass
class ChunkStats:
    input_documents: int = 0
    chunks: int = 0
    merged: int = 0
    dropped_duplicates: int = 0
    dropped_short: int = 0
    total_tokens: int = 0
    avg_tokens: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        avg = self.total_tokens / self.chunks if self.chunks else 0.0
        return {
            "input_documents": self.input_documents,
            "chunks": self.chunks,
            "merged_short_fragments": self.merged,
            "dropped_duplicates": self.dropped_duplicates,
            "dropped_short": self.dropped_short,
            "avg_tokens": round(avg, 1),
        }


class BilingualSplitter:
    """Split bilingual documents into retrieval-friendly chunks."""

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        min_chunk_tokens: int = 30,
        max_chunk_chars: int = 2400,
        add_context_header: bool = True,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_tokens = min_chunk_tokens
        self.max_chunk_chars = max_chunk_chars
        self.add_context_header = add_context_header
        self._splitters = {
            lang: RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=token_count,
                separators=separators_for(lang),
                keep_separator=True,
                add_start_index=True,
            )
            for lang in ("zh", "en", "mixed")
        }

    # ------------------------------------------------------------------ api
    def split_documents(self, documents: Sequence[Document]) -> tuple[List[Document], ChunkStats]:
        stats = ChunkStats(input_documents=len(documents))
        chunks: List[Document] = []
        for doc in documents:
            chunks.extend(self.split_document(doc, stats))
        stats.chunks = len(chunks)
        if chunks:
            stats.total_tokens = sum(int(c.metadata.get("tokens", 0)) for c in chunks)
            stats.avg_tokens = stats.total_tokens / len(chunks)
        return chunks, stats

    def split_document(self, doc: Document, stats: ChunkStats | None = None) -> List[Document]:
        stats = stats or ChunkStats()
        text = normalize_text(doc.page_content or "")
        if not text.strip():
            return []

        lang = doc.metadata.get("lang") or detect_language(text)
        splitter = self._splitters.get(lang, self._splitters["mixed"])
        pieces = splitter.split_text(text)

        pieces = self._merge_short(pieces, stats)
        pieces = [self._enforce_max_chars(p) for p in pieces if p.strip()]

        out: List[Document] = []
        seen: set = set()
        for index, piece in enumerate(pieces):
            body = piece.strip()
            tokens = token_count(body)
            if tokens < max(5, self.min_chunk_tokens // 2):
                stats.dropped_short += 1
                continue
            fingerprint = hashlib.sha1(re.sub(r"\s+", "", body).encode("utf-8")).hexdigest()[:16]
            if fingerprint in seen:
                stats.dropped_duplicates += 1
                continue
            seen.add(fingerprint)

            meta = dict(doc.metadata)
            meta.update({
                "lang": detect_language(body) if len(body) > 120 else lang,
                "chunk_index": index,
                "chunk_hash": fingerprint,
                "tokens": tokens,
                "char_len": len(body),
            })
            content = self._with_header(body, meta)
            out.append(Document(page_content=content, metadata=meta))

        # chunk_count is only known now; keep ids unique & stable.
        for index, chunk in enumerate(out):
            chunk.metadata["chunk_index"] = index
            chunk.metadata["chunk_count"] = len(out)
            chunk.metadata["chunk_id"] = self.chunk_id(chunk)
        return out

    # -------------------------------------------------------------- helpers
    @staticmethod
    def chunk_id(chunk: Document) -> str:
        meta = chunk.metadata
        raw = "|".join(
            str(meta.get(key, ""))
            for key in ("doc_id", "page", "chunk_index", "chunk_hash")
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]

    def _merge_short(self, pieces: List[str], stats: ChunkStats) -> List[str]:
        """Glue fragments shorter than ``min_chunk_tokens`` onto their neighbour."""
        if not pieces:
            return []
        merged: List[str] = []
        for piece in pieces:
            if not piece.strip():
                continue
            if merged and token_count(piece) < self.min_chunk_tokens:
                separator = "" if merged[-1].rstrip().endswith(_SENTENCE_END) else "\n"
                candidate = merged[-1].rstrip() + separator + piece.strip()
                if token_count(candidate) <= self.chunk_size * 1.6:
                    merged[-1] = candidate
                    stats.merged += 1
                    continue
            merged.append(piece)
        # A tiny trailing fragment is folded back into the previous chunk.
        if len(merged) > 1 and token_count(merged[-1]) < self.min_chunk_tokens:
            merged[-2] = merged[-2].rstrip() + "\n" + merged[-1].strip()
            merged.pop()
            stats.merged += 1
        return merged

    def _enforce_max_chars(self, text: str) -> str:
        if len(text) <= self.max_chunk_chars:
            return text
        logger.debug("truncating oversized chunk (%d chars)", len(text))
        return truncate(text, self.max_chunk_chars)

    def _with_header(self, body: str, meta: dict) -> str:
        """Prepend a compact breadcrumb so titles/figures stay retrievable."""
        if not self.add_context_header:
            return body
        filename = meta.get("filename") or meta.get("source") or ""
        parts = [f"《{filename}》"] if filename else []
        page = meta.get("page") or 0
        if page:
            parts.append(f"第{page}页")
        section = (meta.get("section") or "").strip()
        if section:
            parts.append(truncate(section, 60))
        if not parts:
            return body
        return f"[{' · '.join(parts)}]\n{body}"


def chunk_documents(
    documents: Sequence[Document],
    settings=None,
) -> tuple[List[Document], ChunkStats]:
    """Convenience wrapper used by the engine and the tests."""
    if settings is None:
        splitter = BilingualSplitter()
    else:
        splitter = BilingualSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            min_chunk_tokens=settings.min_chunk_tokens,
            max_chunk_chars=settings.max_chunk_chars,
            add_context_header=settings.add_context_header,
        )
    return splitter.split_documents(documents)
