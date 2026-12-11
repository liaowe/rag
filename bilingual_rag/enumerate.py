"""Enumeration questions: "XX 有哪些招式 / 成员 / 名称？".

A single top-k retrieval returns only the two or three passages that happen to match the
question embedding; the full list lives scattered across many chapters.  This module
scans the whole (scoped) corpus for the topic term, then asks the model to extract the
item names from batches of those passages, merging the results in reading order.

列举类问题：全量扫描 + 引号挖掘 + 标准名单对齐

6、检索增强：枚举题
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from bilingual_rag.logging_utils import get_logger
from bilingual_rag.timeline import book_key, volume_of_source

logger = get_logger("enumerate")

LIST_HINTS = (
    "有哪些", "哪些", "名单", "列出", "列举", "都有什么", "都有哪些", "全部",
    "招式", "名称", "成员", "清单", "一览",
)
# Only these questions need a corpus-wide enumeration scan.  Generic "有哪些/哪些"
# questions ("阿飞的朋友有哪些") are relational and should go through normal retrieval —
# treating them as enumeration would scan the whole library and ignore file filters.
ENUM_CUES = ("列出", "列举", "名单", "清单", "一览", "列表", "统计", "一共", "总共")
ENUM_TOPICS = ("招式", "名称", "成员", "曲目", "条目", "角色表", "目录")
TERM_PATTERN = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9]{2,16}?)(?:都|一共|总共)?"
    r"(?:有哪些|包括哪些|都有哪些|有哪几|有几种|的?(?:招式|名称|成员|名单|清单))"
)
QUOTE_RE = re.compile(r"[“\"]([^”\"\n]{2,8})[”\"]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,8}")
CUE_BEFORE = ("一招", "两招", "三招", "使", "发", "连发", "双掌", "掌", "招", "施", "用")
CUE_AFTER = ("掌", "招", "拳", "腿", "指", "爪", "剑", "刀")


def is_enumeration_question(question: str) -> bool:
    lowered = (question or "").lower()
    if any(cue in lowered for cue in ENUM_CUES):
        return True
    if not any(topic in lowered for topic in ENUM_TOPICS):
        return False
    return any(hint in lowered for hint in ("哪些", "哪几", "几种", "多少个", "全"))


def question_term(question: str) -> str:
    match = TERM_PATTERN.search(question or "")
    if match:
        term = match.group(1).strip(" 　的")
        if term and term not in ("它", "他", "她", "这个", "这些"):
            return term
    return ""


def _order(doc: Any):
    meta = doc.metadata
    return (
        book_key(str(meta.get("source", ""))),
        volume_of_source(str(meta.get("source", ""))),
        int(meta.get("page", 0) or 0),
        int(meta.get("chunk_index", 0) or 0),
    )


def scan_term_chunks(
    documents: Sequence[Any],
    term: str,
    limit: int = 120,
    subject: Optional[str] = None,
) -> List[Any]:
    """All chunks mentioning ``term`` in reading order (optionally with the subject)."""
    if not term:
        return []
    matches = [
        doc for doc in documents
        if term in doc.page_content and (not subject or subject in doc.page_content)
    ]
    matches.sort(key=_order)
    logger.info("enumeration scan for %r: %d/%d chunks", term, len(matches), len(documents))
    return matches[:limit]


def first_seen_order(items: Sequence[str], chunks: Sequence[Any]) -> List[str]:
    """Order extracted items by where they first occur in the scanned chunks."""
    position: Dict[str, int] = {}
    for index, chunk in enumerate(chunks):
        text = chunk.page_content
        for item in items:
            if item in text and item not in position:
                position[item] = index
    return sorted(items, key=lambda item: position.get(item, 10**6))


STRONG_CUES = ("一招", "两招", "三招", "连发", "双掌", "使一招", "施一招", "一手", "掌法", "招式")


def mine_quoted_items(
    documents: Sequence[Any],
    limit: int = 600,
) -> List[str]:
    """Mine quoted phrases such as 「一招“利涉大川”」 as item candidates.

    Novels rarely repeat the full topic term when naming a move/item, but they do quote
    the name right after 一招/两招/双掌/连发.  Scanning the whole corpus with these
    strong cues is cheap and catches names that live far away from the topic term.
    """
    counts: Dict[str, int] = {}
    for doc in documents:
        text = doc.page_content
        if "招" not in text and "掌" not in text:
            continue
        for match in QUOTE_RE.finditer(text):
            phrase = match.group(1).strip()
            if not CJK_RE.fullmatch(phrase):
                continue
            before = text[max(0, match.start() - 12):match.start()]
            if any(cue in before for cue in STRONG_CUES):
                counts[phrase] = counts.get(phrase, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    return [phrase for phrase, _count in ordered][:limit]
