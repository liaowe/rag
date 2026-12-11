"""Bilingual text helpers: language detection, normalisation, tokenisation.

The same helpers are shared by the chunker, the BM25 index and the rerankers so
that Chinese and English are treated consistently across the whole pipeline.

3、文档入库：文本清洗、语言识别（zh/en/mixed）、jieba 分词、token 计数
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Iterable, List, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Character classes
# --------------------------------------------------------------------------- #
CJK_RANGES = (
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0x3400, 0x4DBF),   # CJK Extension A
    (0x30A0, 0x30FF),   # Katakana
    (0x3040, 0x309F),   # Hiragana
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
    (0x20000, 0x2A6DF),  # CJK Extension B
)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-_]*")
_SENTENCE_END_ZH = "。！？；…"
_SENTENCE_END_EN = ".!?;"
_WS_RE = re.compile(r"[ \t\u00a0\u3000]+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff\u2060]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

EN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "our", "she", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
    "can", "could", "do", "does", "did", "not", "no", "so", "than", "too", "very",
}

ZH_STOPWORDS = {
    "的", "了", "和", "是", "在", "我", "有", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "那", "这个", "那个", "什么", "怎么", "如何", "哪些", "以及",
    "并且", "但是", "因为", "所以", "如果", "可以", "进行", "通过", "对于", "关于",
    "吗", "呢", "吧", "啊", "与", "及", "或", "为", "以", "被", "把", "从", "对",
    "中", "里", "后", "前", "时", "等", "各", "该", "其", "之",
}

_JIEBA_READY = False


def _ensure_jieba():
    """Import jieba lazily and silence its noisy first-run logging."""
    global _JIEBA_READY
    if _JIEBA_READY:
        return True
    try:
        import logging

        import jieba

        jieba.setLogLevel(logging.WARNING)
        _JIEBA_READY = True
        return True
    except Exception:  # pragma: no cover - jieba is a hard requirement
        return False


# --------------------------------------------------------------------------- #
# Language detection
# --------------------------------------------------------------------------- #
def count_cjk(text: str) -> int:
    return len(_CJK_RE.findall(text))


def count_latin_words(text: str) -> int:
    return len(_LATIN_WORD_RE.findall(text))


def detect_language(text: str) -> str:
    """Return ``'zh'``, ``'en'`` or ``'mixed'`` for a piece of text.

    The heuristic compares CJK characters with Latin words; a document that mixes
    both (technical PDFs usually do) is reported as ``mixed`` once the minority
    script exceeds ~15% of the signal.
    """
    if not text or not text.strip():
        return "en"
    cjk = count_cjk(text)
    words = count_latin_words(text)
    if cjk == 0 and words == 0:
        return "en"
    if cjk == 0:
        return "en"
    if words == 0:
        return "zh"
    # Roughly one CJK char carries as much meaning as one English word.
    cjk_share = cjk / (cjk + words)
    if cjk_share >= 0.85:
        return "zh"
    if cjk_share <= 0.15:
        return "en"
    return "mixed"


def language_label(lang: str) -> str:
    return {"zh": "中文", "en": "English", "mixed": "中英混合"}.get(lang, lang)


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
_QUERY_SPACE_RE = re.compile(r"[ \t\u3000]+")
_QUERY_TAIL_RE = re.compile(r"[\s?？!！。.,，;；:：]+$")


def normalize_query(text: str) -> str:
    """Normalise a user question for retrieval (display keeps the original).

    * NFKC: full-width digits/Latin/punctuation become half-width, so "ＡＢＣ？" and
      "ABC?" tokenise the same;
    * collapse runs of spaces (including 全角空格) left by copy-paste;
    * strip trailing question marks / periods, which otherwise hurt BM25 matches.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _QUERY_SPACE_RE.sub(" ", text).strip()
    text = _QUERY_TAIL_RE.sub("", text).strip()
    return text


def normalize_text(text: str, *, join_wrapped_lines: bool = True) -> str:
    """Clean raw extracted text while preserving paragraph structure.

    Handles the usual PDF artefacts: soft hyphen line breaks, full-width forms,
    zero-width characters and manual line wrapping inside Chinese paragraphs.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2028", "\n").replace("\u2029", "\n\n")

    lines = [line.strip() for line in text.split("\n")]
    if not join_wrapped_lines:
        return _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()

    merged: List[str] = []
    for line in lines:
        if not line:
            merged.append("")
            continue
        if merged and merged[-1]:
            prev = merged[-1]
            if _should_join(prev, line):
                # Chinese never uses a space at a line break, even when the line
                # starts with a Latin token ("血型为O" + "型").
                joiner = "" if (_ends_with_cjk(prev) or _starts_with_cjk(line)) else " "
                if prev.endswith("-") and line[:1].islower():
                    merged[-1] = prev[:-1] + line
                else:
                    merged[-1] = prev + joiner + line
                continue
        merged.append(line)

    out = "\n".join(merged)
    out = _WS_RE.sub(" ", out)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out)
    out = collapse_cjk_spaces(out)
    return out.strip()


_CJK_CHAR = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_CJK_GAP_RE = re.compile(rf"(?<=[{_CJK_CHAR}])[ \t]+(?=[{_CJK_CHAR}])")
_CJK_BEFORE_PUNCT_RE = re.compile(rf"(?<=[{_CJK_CHAR}])[ \t]+(?=[，。！？；：、）」』》】])")
_CJK_AFTER_PUNCT_RE = re.compile(rf"(?<=[（「『《【])[ \t]+(?=[{_CJK_CHAR}])")
_CJK_AFTER_CLOSE_PUNCT_RE = re.compile(rf"(?<=[，。！？；：、）」』》】])[ \t]+(?=[{_CJK_CHAR}])")


def collapse_cjk_spaces(text: str) -> str:
    """Remove spaces that OCR inserts between Chinese characters.

    Windows OCR returns ``"壶 口 瀑 布"``; the same artefact shows up in some
    PDFs that letter-space their text.  Spaces between CJK characters (and next
    to CJK punctuation) carry no meaning, so they are removed.
    """
    if not text:
        return text
    previous = None
    current = text
    while previous != current:  # "字 字 字" needs several passes
        previous = current
        current = _CJK_GAP_RE.sub("", current)
    current = _CJK_BEFORE_PUNCT_RE.sub("", current)
    current = _CJK_AFTER_PUNCT_RE.sub("", current)
    current = _CJK_AFTER_CLOSE_PUNCT_RE.sub("", current)
    return current


def _ends_with_cjk(text: str) -> bool:
    return bool(text) and bool(_CJK_RE.match(text[-1]))


def _starts_with_cjk(text: str) -> bool:
    return bool(text) and bool(_CJK_RE.match(text[0]))


def _should_join(prev: str, nxt: str) -> bool:
    """Decide whether two physical lines belong to the same logical sentence."""
    if not prev or not nxt:
        return False
    if len(prev) < 25 and prev.endswith(("。", "！", "？", ".", ":", "：")):
        return False
    if prev.endswith(("。", "！", "？", "…")):
        return _starts_with_cjk(nxt) and len(prev) < 200
    if prev.endswith((".", "!", "?", ":")):
        return False
    if _ends_with_cjk(prev):
        # Chinese paragraphs wrap freely, even before a number or a Latin token
        # ("体重为\n78 公斤").
        return _starts_with_cjk(nxt) or bool(re.match(r"[A-Za-z0-9（(\[]", nxt))
    if _starts_with_cjk(nxt) and re.search(r"[A-Za-z0-9]$", prev):
        # ... and a Chinese sentence may resume after a Latin/number token
        # ("血型为O\n型").
        return True
    # Latin line wraps: join when the next line starts with a lower-case token.
    return bool(re.match(r"[a-z0-9(\[]", nxt))


def clean_for_display(text: str, limit: int | None = None) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if limit is not None and len(text) > limit:
        return text[: max(0, limit - 1)].rstrip() + "…"
    return text


_HEADER_RE = re.compile(r"^\[《[^》]*》[^\n]*\]\n")


def strip_context_header(text: str) -> str:
    """Remove the ``[《file》 · p.3 · heading]`` breadcrumb added at chunk time."""
    return _HEADER_RE.sub("", text or "", count=1)


# --------------------------------------------------------------------------- #
# OCR clean-up
# --------------------------------------------------------------------------- #
_OCR_D = r"[0-9０-９]"
_OCR_TIMESTAMP_RE = re.compile(
    rf"{_OCR_D}{{1,2}}\s*[/／.．\-－]\s*{_OCR_D}{{1,2}}\s*[/／.．\-－]\s*{_OCR_D}{{2,4}}"
    rf"\s*[,，]?\s*{_OCR_D}{{1,2}}\s*[:：]\s*{_OCR_D}{{2}}\s*(?:AM|PM|上午|下午)?",
    re.IGNORECASE,
)
_OCR_URL_RE = re.compile(
    r"(https?://|www\.|\.wikipedia\.org|w/index\.php|openlibrary\.org|web\.archive\.org)",
    re.IGNORECASE,
)
_OCR_RETRIEVED_RE = re.compile(r"(检索自|Retrieved from|Retrleved from|原始内容存档)", re.IGNORECASE)
_OCR_CHROME_RE = re.compile(
    r"(维基百科|自由的百科全书|自由的白科全书|白科全书|维基白科|一维基白科|Wikipedia)",
    re.IGNORECASE,
)
_OCR_NOISE_ONLY_RE = re.compile(r"^[\W_]+$")


def clean_ocr_text(text: str) -> str:
    """Drop OCR artefacts: browser-chrome headers, timestamps, URLs, site titles.

    Scanned screenshots of web pages (very common in travel/encyclopaedia PDFs)
    carry a print timestamp, the site title and the source URL on every page —
    Windows OCR merges those blocks into the page text.  Removing them keeps the
    embeddings focused on the article body.
    """
    if not text:
        return ""
    kept: List[str] = []
    for raw in text.splitlines():
        line = collapse_cjk_spaces(raw).strip()
        line = _OCR_TIMESTAMP_RE.sub(" ", line).strip()
        if not line or len(line) <= 2:
            continue
        if _OCR_URL_RE.search(line) or _OCR_RETRIEVED_RE.search(line):
            continue
        stripped = _OCR_CHROME_RE.sub("", line).strip(" -—–·|")
        if len(stripped) <= 3 or _OCR_NOISE_ONLY_RE.match(stripped):
            continue
        if kept and kept[-1] == stripped:  # consecutive duplicates
            continue
        kept.append(stripped)
    return "\n".join(kept)


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
def tokenize(text: str, *, use_jieba: bool = True) -> List[str]:
    """Bilingual tokeniser used by BM25 and lexical overlap scoring.

    Chinese runs go through jieba's search mode (which emits both words and
    sub-words, improving recall), ASCII runs are lower-cased words.  Stop words
    are removed and single-character CJK tokens are kept because they often
    carry meaning in Chinese queries.
    """
    if not text:
        return []
    tokens: List[str] = []
    if use_jieba and _ensure_jieba():
        import jieba

        for segment in _split_runs(text):
            if _CJK_RE.search(segment):
                for piece in jieba.cut_for_search(segment):
                    piece = piece.strip().lower()
                    if piece and piece not in ZH_STOPWORDS and not piece.isspace():
                        tokens.append(piece)
            else:
                for word in _ASCII_WORD_RE.findall(segment.lower()):
                    if word not in EN_STOPWORDS and len(word) > 1:
                        tokens.append(word)
    else:  # pragma: no cover - fallback when jieba is unavailable
        for segment in _split_runs(text):
            if _CJK_RE.search(segment):
                chars = [c for c in segment if _CJK_RE.match(c)]
                tokens.extend([c for c in chars if c not in ZH_STOPWORDS])
                tokens.extend(
                    "".join(chars[i:i + 2]) for i in range(len(chars) - 1)
                )
            else:
                tokens.extend(
                    w for w in _ASCII_WORD_RE.findall(segment.lower())
                    if w not in EN_STOPWORDS and len(w) > 1
                )
    return tokens


def _split_runs(text: str) -> List[str]:
    """Split text into alternating CJK / non-CJK runs."""
    runs: List[str] = []
    current: List[str] = []
    current_is_cjk: bool | None = None
    for char in text:
        is_cjk = bool(_CJK_RE.match(char))
        if char.isspace():
            # Whitespace belongs to the run it follows, keeping words intact.
            current.append(char)
            continue
        if current_is_cjk is None or is_cjk == current_is_cjk:
            current.append(char)
            current_is_cjk = is_cjk
        else:
            runs.append("".join(current))
            current = [char]
            current_is_cjk = is_cjk
    if current:
        runs.append("".join(current))
    return runs or [text]


def token_count(text: str) -> int:
    """Approximate "bilingual token" count used for chunk sizing.

    CJK characters count as 1 token each, English words as 1 token each.  This
    keeps Chinese and English chunks comparable in size for the LLM context.
    """
    if not text:
        return 0
    return count_cjk(text) + len(_LATIN_WORD_RE.findall(text))


def split_sentences(text: str, lang: str | None = None) -> List[str]:
    """Language-aware sentence splitter (used for extractive answers)."""
    text = (text or "").strip()
    if not text:
        return []
    lang = lang or detect_language(text)
    if lang == "zh":
        parts = re.split(r"(?<=[。！？；…!?])|\n+", text)
    else:
        parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def lexical_overlap(query_tokens: Sequence[str], text_tokens: Sequence[str]) -> float:
    """Fraction of query tokens present in the text (0..1)."""
    if not query_tokens:
        return 0.0
    text_set = set(text_tokens)
    hit = sum(1 for tok in set(query_tokens) if tok in text_set)
    return hit / len(set(query_tokens))


def term_frequencies(tokens: Iterable[str]) -> Counter:
    return Counter(tokens)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimensions differ")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def stable_hash(text: str, buckets: int) -> int:
    """Deterministic, process-independent hash (Python's hash() is salted)."""
    import hashlib

    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % buckets


def shingles(text: str, n: int = 2, *, max_chars: int = 20000) -> List[str]:
    """Character n-grams over the whole text, used for near-duplicate detection."""
    text = re.sub(r"\s+", "", text or "")[:max_chars]
    if len(text) < n:
        return [text] if text else []
    return [text[i:i + n] for i in range(len(text) - n + 1)]


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def guess_section_heading(line: str, lang: str | None = None) -> bool:
    """Heuristic: does this line look like a section heading?"""
    line = (line or "").strip()
    if not line or len(line) > 60:
        return False
    if re.match(r"^(\d+(\.\d+)*|[一二三四五六七八九十]+[、.])\s*\S", line):
        return True
    if line.lower().startswith(("chapter", "section", "appendix", "part ")):
        return True
    if line.endswith(("：", ":")) and len(line) <= 30:
        return True
    return False


def truncate(text: str, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


def ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    return ascii_chars / len(text)


def dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def ngrams(tokens: Sequence[str], n: int) -> List[Tuple[str, ...]]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
