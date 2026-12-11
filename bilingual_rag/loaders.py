"""Document loading for the bilingual RAG pipeline.

Supported formats (all local, no network):

* ``.pdf``  – page level extraction with clear Chinese/English text handling
* ``.txt`` / ``.md`` / ``.markdown`` – encoding sniffing (UTF-8 / GB18030 / UTF-16)

Each produced ``Document`` carries the metadata the rest of the pipeline relies
on: ``source``, ``filename``, ``page``, ``lang``, ``section`` and ``doc_id``.

3、文档入库
扫描 `input/`，解析 PDF/TXT/MD/DOCX(logging_utils:文本清洗、语言识别（zh/en/mixed）、jieba 分词、token 计数)；生成 `manifest.json` 文件指纹；
    无文本层时调用 OCR
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from langchain_core.documents import Document

from bilingual_rag.logging_utils import get_logger
from bilingual_rag.text_utils import (
    clean_ocr_text,
    detect_language,
    normalize_text,
    token_count,
)

logger = get_logger("loaders")

_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "big5", "utf-16", "latin-1")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


@dataclass
class LoadStats:
    files: int = 0
    pages: int = 0
    skipped_files: List[str] = field(default_factory=list)
    empty_pages: int = 0
    ocr_pages: int = 0
    no_text: List[Dict[str, str]] = field(default_factory=list)

    def merge(self, other: "LoadStats") -> None:
        self.files += other.files
        self.pages += other.pages
        self.empty_pages += other.empty_pages
        self.ocr_pages += other.ocr_pages
        self.skipped_files.extend(other.skipped_files)
        self.no_text.extend(other.no_text)

    def note_no_text(self, source: str, reason: str) -> None:
        self.no_text.append({"source": source, "reason": reason})


def file_sha1(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def doc_id_for(path: Path, root: Path | None = None) -> str:
    """Stable, path-independent document id."""
    try:
        rel = path.relative_to(root) if root else path
    except ValueError:
        rel = path
    return hashlib.sha1(str(rel).replace("\\", "/").encode("utf-8")).hexdigest()[:16]


def iter_input_files(input_dir: Path, suffixes: Sequence[str]) -> List[Path]:
    """Recursively list supported files, deterministic order."""
    suffixes = tuple(s.lower() for s in suffixes)
    if not input_dir.exists():
        return []
    files = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in suffixes and not p.name.startswith("~$")
    ]
    return sorted(files, key=lambda p: str(p).lower())


# --------------------------------------------------------------------------- #
# Individual format loaders
# --------------------------------------------------------------------------- #
def _load_pdf(
    path: Path,
    root: Path,
    stats: LoadStats,
    settings: Any | None = None,
    doc_hash: str | None = None,
) -> List[Document]:
    from pypdf import PdfReader

    docs: List[Document] = []
    reader = PdfReader(str(path), strict=False)
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            logger.warning("encrypted PDF skipped: %s", path.name)
            stats.skipped_files.append(str(path))
            return docs

    source = str(path.relative_to(root).as_posix()) if root in path.parents else path.name
    base_meta = {
        "source": source,
        "filename": path.name,
        "doc_type": "pdf",
        "doc_id": doc_id_for(path, root),
        "file_size": path.stat().st_size,
        "total_pages": len(reader.pages),
    }

    raw_pages: List[str] = []
    for index, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # pragma: no cover - malformed PDF page
            logger.debug("page %s of %s failed: %s", index + 1, path.name, exc)
            text = ""
        raw_pages.append(text)

    # ---- OCR fallback for pages without a text layer (scanned documents) ----
    ocr_pages: Dict[int, str] = {}
    min_chars = getattr(settings, "ocr_min_chars", 20) if settings is not None else 20
    mode = getattr(settings, "ocr_mode", "off") if settings is not None else "off"
    if mode != "off" and settings is not None:
        if mode == "always":
            candidates = list(range(1, len(raw_pages) + 1))
        else:
            candidates = [
                index + 1 for index, text in enumerate(raw_pages)
                if token_count(text) < min_chars
            ]
        if candidates:
            ocr_pages = _run_ocr(path, source, candidates, settings, stats, doc_hash)

    boilerplate = _detect_boilerplate(raw_pages) if len(raw_pages) > 3 else set()

    for index, raw in enumerate(raw_pages):
        page_number = index + 1
        used_ocr = False
        page_text = raw
        ocr_text = ocr_pages.get(page_number, "")
        if ocr_text and token_count(ocr_text) > token_count(raw):
            page_text = clean_ocr_text(ocr_text)
            used_ocr = True
        text = normalize_text(_strip_boilerplate(page_text, boilerplate))
        if token_count(text) < 5:
            stats.empty_pages += 1
            continue
        meta = dict(base_meta)
        meta.update({
            "page": page_number,
            "lang": detect_language(text),
            "section": _guess_pdf_section(text),
        })
        if used_ocr:
            meta["ocr"] = True
        docs.append(Document(page_content=text, metadata=meta))
    stats.pages += len(raw_pages)

    if not docs:
        reason = "scanned PDF without a text layer"
        if mode == "off":
            reason += " (OCR disabled: BRAG_OCR_MODE=off)"
        elif ocr_pages:
            reason += " (OCR produced no text)"
        stats.note_no_text(source, reason)
    return docs


def _run_ocr(
    path: Path,
    source: str,
    page_numbers: Sequence[int],
    settings: Any,
    stats: LoadStats,
    doc_hash: str | None,
) -> Dict[int, str]:
    """OCR the given pages, tolerating a missing/unusable OCR backend."""
    try:
        from bilingual_rag.ocr import OcrEngine, OcrUnavailable
    except ImportError as exc:  # pragma: no cover
        logger.warning("OCR module unavailable: %s", exc)
        return {}

    try:
        engine = OcrEngine(
            cache_dir=settings.ocr_cache_dir,
            dpi=settings.ocr_dpi,
            lang=settings.ocr_lang,
            backend=settings.ocr_backend,
            tesseract_cmd=getattr(settings, "tesseract_cmd", None),
        )
        result = engine.ocr_pdf_pages(path, doc_hash or file_sha1(path), page_numbers)
    except OcrUnavailable as exc:
        logger.warning(
            "OCR unavailable for %s (%s); pages without a text layer stay empty. "
            "Install OCR support with: pip install -r requirements-ocr.txt",
            source,
            exc,
        )
        return {}
    except Exception as exc:  # pragma: no cover - malformed PDF / render issues
        logger.error("OCR failed for %s: %s", source, exc)
        return {}

    stats.ocr_pages += len(result.pages)
    return result.pages


def _detect_boilerplate(pages: Sequence[str], ratio: float = 0.6) -> set:
    """Find header/footer lines repeated on most pages (running titles, page numbers)."""
    if not pages:
        return set()
    counts: Dict[str, int] = {}
    for page in pages:
        lines = [ln.strip() for ln in (page or "").split("\n") if ln.strip()]
        # only first two and last two lines can realistically be boilerplate
        candidates = set(lines[:2] + lines[-2:])
        for line in candidates:
            if len(line) > 120:
                continue
            counts[line] = counts.get(line, 0) + 1
    threshold = max(3, int(len(pages) * ratio))
    flagged = {line for line, count in counts.items() if count >= threshold}
    # Never strip likely content: drop lines that look like full sentences.
    return {line for line in flagged if token_count(line) <= 12}


def _strip_boilerplate(text: str, boilerplate: set) -> str:
    if not boilerplate or not text:
        return text
    kept = []
    for line in text.split("\n"):
        if line.strip() in boilerplate:
            continue
        if re.fullmatch(r"[-–—\s]*\d{1,4}[-–—\s]*", line.strip()):
            continue  # bare page number
        kept.append(line)
    return "\n".join(kept)


def _guess_pdf_section(text: str) -> str:
    """A short heading line of the page, used as a citation breadcrumb.

    PDF extraction often glues a heading to its body text ("四、体检结果张三九..."),
    so only accept genuinely short, punctuation-free lines.  An empty section is
    better than a misleading one.
    """
    for line in (text or "").split("\n"):
        line = line.strip()
        if not line or len(line) > 30 or len(line) < 4:
            continue
        if re.fullmatch(r"\d{1,3}\s*[/／]\s*\d{1,3}", line):
            continue  # "1 / 2" page counter, not a heading
        if any(token in line for token in "。！？；，,;!?"):
            continue
        if re.match(r"^(\d+(\.\d+)*|[一二三四五六七八九十]+[、.])\s*\S", line) or line.endswith(("：", ":")):
            return line.rstrip("：:")
    return ""


def _read_text_file(path: Path) -> str:
    for encoding in _ENCODINGS:
        try:
            return path.read_text(encoding=encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return path.read_bytes().decode("utf-8", errors="replace")  # pragma: no cover


def _load_text(path: Path, root: Path, stats: LoadStats) -> List[Document]:
    text = _read_text_file(path)
    base_meta = {
        "source": str(path.relative_to(root).as_posix()) if root in path.parents else path.name,
        "filename": path.name,
        "doc_type": path.suffix.lower().lstrip(".") or "txt",
        "doc_id": doc_id_for(path, root),
        "file_size": path.stat().st_size,
        "page": 0,
    }
    stats.pages += 1

    if path.suffix.lower() in {".md", ".markdown"}:
        return _load_markdown_sections(text, base_meta)

    cleaned = normalize_text(text)
    if token_count(cleaned) < 5:
        stats.empty_pages += 1
        return []
    meta = dict(base_meta)
    meta.update({"lang": detect_language(cleaned), "section": ""})
    return [Document(page_content=cleaned, metadata=meta)]


def _load_markdown_sections(text: str, base_meta: dict) -> List[Document]:
    """Split markdown on headings so each chunk knows its section."""
    docs: List[Document] = []
    stack: List[tuple] = []  # (level, title)
    buffer: List[str] = []
    current_section = ""

    def flush() -> None:
        nonlocal buffer, current_section
        body = normalize_text("\n".join(buffer))
        buffer = []
        if token_count(body) < 5:
            return
        meta = dict(base_meta)
        meta.update({
            "lang": detect_language(body),
            "section": current_section,
        })
        docs.append(Document(page_content=body, metadata=meta))

    for line in text.splitlines():
        match = _MD_HEADING_RE.match(line.strip())
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_section = " > ".join(t for _, t in stack)
            continue
        buffer.append(line)
    flush()
    return docs


def _load_docx(path: Path, root: Path, stats: LoadStats) -> List[Document]:  # pragma: no cover
    try:
        import docx  # type: ignore
    except ImportError:
        logger.warning("python-docx not installed, skipping %s", path.name)
        stats.skipped_files.append(str(path))
        return []
    document = docx.Document(str(path))
    paragraphs = [p.text for p in document.paragraphs]
    text = normalize_text("\n".join(paragraphs))
    if token_count(text) < 5:
        return []
    meta = {
        "source": path.name,
        "filename": path.name,
        "doc_type": "docx",
        "doc_id": doc_id_for(path, root),
        "file_size": path.stat().st_size,
        "page": 0,
        "lang": detect_language(text),
        "section": "",
    }
    stats.pages += 1
    return [Document(page_content=text, metadata=meta)]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_file(
    path: Path,
    root: Path | None = None,
    stats: LoadStats | None = None,
    settings: Any | None = None,
    doc_hash: str | None = None,
) -> List[Document]:
    root = root or path.parent
    stats = stats or LoadStats()
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            return _load_pdf(path, root, stats, settings=settings, doc_hash=doc_hash)
        if suffix == ".docx":
            return _load_docx(path, root, stats)
        return _load_text(path, root, stats)
    except Exception as exc:
        logger.error("failed to load %s: %s", path, exc)
        stats.skipped_files.append(f"{path} ({exc})")
        return []


def load_documents(
    input_dir: Path,
    suffixes: Sequence[str] | None = None,
    settings: Any | None = None,
) -> tuple[List[Document], LoadStats]:
    """Load every supported document under ``input_dir``."""
    suffixes = suffixes or (".pdf", ".txt", ".md", ".markdown", ".docx")
    input_dir = Path(input_dir)
    stats = LoadStats()
    documents: List[Document] = []
    for path in iter_input_files(input_dir, suffixes):
        stats.files += 1
        docs = load_file(path, root=input_dir, stats=stats, settings=settings)
        documents.extend(docs)
        logger.info("loaded %-40s %3d page(s)", path.name, len(docs))
    return documents, stats


def load_paths(
    paths: Iterable[Path],
    root: Path | None = None,
    settings: Any | None = None,
) -> tuple[List[Document], LoadStats]:
    """Load an explicit list of files (used by the CLI ``--files`` option)."""
    stats = LoadStats()
    documents: List[Document] = []
    for path in paths:
        path = Path(path)
        stats.files += 1
        documents.extend(
            load_file(path, root=root or path.parent, stats=stats, settings=settings)
        )
    return documents, stats
