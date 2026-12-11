"""Narrative timeline: chapter numbers and first-appearance order.

Aggregation questions such as "韦小宝的七个老婆，认识的先后顺序是什么" cannot be
answered from any single chunk — the evidence is scattered across volumes.  This
module derives two cheap, corpus-grounded signals from the indexed chunks:

* **chapter numbers** (``第十回``).  Headings only appear on the first chunk of a
  chapter, so the number is propagated forward in reading order; every chunk then
  knows its chapter and can be cited as ``第10回``.
* **first appearance** of a name.  Scanning chunks in reading order (volume,
  page, chunk) gives the position where a character is first mentioned, which is
  the best available proxy for "when did 韦小宝 meet X" and is far more reliable
  than asking the model to recall a 1.7M-character novel.

Nothing is persisted: building the index scans the chunks once (~1-3 s for 18k
chunks) and is cached in memory for the process lifetime.

顺序/首次类问题：回目传播、首次同场、别名冲突归属

6、检索增强：顺序题
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from bilingual_rag.logging_utils import get_logger

logger = get_logger("timeline")

CHAPTER_RE = re.compile(r"第([一二三四五六七八九十百千零〇两]{1,6})回")
VOLUME_RE = re.compile(r"[（(]([一二三四五六七八九十]{1,3})[)）]")
_VOLUME_SUFFIX_RE = re.compile(r"[（(][一二三四五六七八九十百零〇]{1,3}[)）]$")

# "正式相识" cues: self-introduction, third-party introduction, or the character
# speaking (which implies they have already been introduced to the protagonist).
INTRO_CUES = (
    "我叫", "在下", "本人", "小女子", "贱名", "我姓", "名字叫", "名叫", "叫做",
    "这是", "这位是", "她叫", "他叫", "便是", "就是", "自称", "人称", "外号",
)
SPEECH_CUES = ("道", "说", "问", "笑道", "叫道", "骂道", "喝道", "叹道", "低声道", "大声道")
SPEECH_WINDOW = 6
CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}

# words that show up in "entity" queries but are not entities
STOPWORDS = {
    "韦小宝", "第一次", "初次", "第一次见", "遇见", "遇到", "相识", "认识", "见面",
    "顺序", "先后", "时间", "首次", "出场", "原文", "小说", "原著", "情节", "角色",
    "哪些", "什么", "怎么", "如何", "几个", "七个", "老婆", "夫人", "关系", "资料",
    "书中", "第几回", "哪一回", "列表", "分别", "介绍", "简介", "人物", "故事",
}


# Generic titles are mentioned long before a character actually appears/meets anyone
# ("公主" in chapter 4 vs. meeting 建宁 in chapter 21).  Distinctive appellations
# ("小郡主", "洪夫人", "绿衣女郎") are as good as a proper name, so the two are treated
# differently: aliases participate in the primary scan, titles are only a fallback.
GENERIC_TITLES = {
    "公主", "夫人", "郡主", "小姐", "姑娘", "娘娘", "少爷", "老爷", "公子", "公子爷",
    "师父", "师傅", "和尚", "皇帝", "皇上", "太后", "皇后", "王爷", "贝勒", "格格",
    "大人", "先生", "小娘子", "老婆", "妻子", "娘子", "姑娘家",
    # kinship terms are used for many people and must not identify a character
    "姑姑", "姐姐", "妹妹", "哥哥", "弟弟", "婆婆", "阿姨", "大叔", "伯伯", "叔叔",
    "婶婶", "嫂子", "师姐", "师妹", "师兄", "师弟", "大小姐", "二小姐",
}


def split_aliases(aliases: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Split aliases into (distinctive names, generic titles)."""
    distinctive: List[str] = []
    titles: List[str] = []
    for alias in aliases:
        alias = str(alias).strip()
        if not alias:
            continue
        if alias in GENERIC_TITLES:
            titles.append(alias)
        else:
            distinctive.append(alias)
    return distinctive, titles


def cn_to_int(text: str) -> int:
    """Convert a Chinese numeral such as ``二十三`` to ``23``."""
    if not text:
        return 0
    total, section, number = 0, 0, 0
    for char in text:
        if char in CN_DIGITS:
            number = CN_DIGITS[char]
        elif char in CN_UNITS:
            section += (number or 1) * CN_UNITS[char]
            number = 0
    return total + section + number


def chapter_of_text(text: str) -> Optional[int]:
    match = CHAPTER_RE.search(text or "")
    return cn_to_int(match.group(1)) if match else None


def volume_of_source(source: str) -> int:
    match = VOLUME_RE.search(source or "")
    return cn_to_int(match.group(1)) if match else 0


def book_key(source: str) -> str:
    """Identify the book a file belongs to, ignoring the volume suffix.

    ``.../神雕侠侣(一).pdf`` .. ``神雕侠侣(四).pdf`` all map to ``神雕侠侣`` so the
    timeline can cover every volume of the same novel — while still excluding
    unrelated books (which is what caused the 曾柔/倚天屠龙记 contamination).
    """
    stem = Path(str(source)).stem
    return _VOLUME_SUFFIX_RE.sub("", stem).strip()


def sources_for_books(retrieved_sources: Iterable[str], all_sources: Iterable[str]) -> List[str]:
    """Expand retrieved files to all volumes of the same book(s)."""
    keys = {book_key(source) for source in retrieved_sources if source}
    if not keys:
        return []
    scoped = [source for source in all_sources if book_key(source) in keys]
    # sort by book then volume number: 一/二/三 do not sort like 1/2/3 as text
    return sorted(set(scoped), key=lambda source: (book_key(source), volume_of_source(source),
                                                  str(source)))


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(mark, 0, start) for mark in "。！？\n") + 1
    right_candidates = [text.find(mark, end) for mark in "。！？\n"]
    right_candidates = [pos for pos in right_candidates if pos != -1]
    right = min(right_candidates) + 1 if right_candidates else len(text)
    return text[left:right]


def looks_like_introduction(text: str, term: str) -> bool:
    """Does ``term`` appear as a self/other introduction or as a speaker?"""
    start = 0
    while True:
        position = text.find(term, start)
        if position == -1:
            return False
        end = position + len(term)
        sentence = _sentence_around(text, position, end)
        if any(cue in sentence for cue in INTRO_CUES):
            # the cue must be near the name, not anywhere in a long sentence
            for cue in INTRO_CUES:
                cue_pos = sentence.find(cue)
                name_pos = sentence.find(term)
                if cue_pos != -1 and abs(cue_pos - name_pos) <= 30:
                    return True
        tail = text[end:end + SPEECH_WINDOW]
        if any(cue in tail for cue in SPEECH_CUES):
            return True
        start = end
    return False


def _order_key(document: Any) -> Tuple[str, int, int, int]:
    """Reading order: book, volume number, page, chunk index.

    Sorting by raw file name is not enough because Chinese numerals (一/二/三) do not
    sort like 1/2/3, and ``金庸作品集(09)：神雕侠侣(一).pdf`` also carries a catalog
    number in parentheses.
    """
    meta = document.metadata
    source = str(meta.get("source", ""))
    return (
        book_key(source),
        volume_of_source(source),
        int(meta.get("page", 0) or 0),
        int(meta.get("chunk_index", 0) or 0),
    )


@dataclass
class Occurrence:
    name: str
    chapter: int
    volume: int
    page: int
    chunk_index: int
    chunk_id: str
    source: str
    snippet: str
    document: Any = None

    @property
    def order_key(self) -> Tuple[str, int, int, int]:
        return (book_key(self.source), self.volume, self.page, self.chunk_index)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "chapter": self.chapter,
            "volume": self.volume,
            "page": self.page,
            "source": self.source,
            "chunk_id": self.chunk_id,
            "snippet": self.snippet,
        }


@dataclass
class NarrativeIndex:
    documents: List[Any] = field(default_factory=list)
    chapters: Dict[int, int] = field(default_factory=dict)  # id(document) -> chapter

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, documents: Sequence[Any], sources: Optional[Sequence[str]] = None) -> "NarrativeIndex":
        """Build the index, optionally restricted to the given source files.

        Restriction matters: scanning the whole library for a character name would
        match the same name in unrelated books (e.g. a knight-errant novel) and
        produce a nonsense timeline.
        """
        wanted = set(sources or [])
        selected = [
            doc for doc in documents
            if not wanted or str(doc.metadata.get("source", "")) in wanted
        ]
        ordered = sorted(selected, key=_order_key)
        chapters: Dict[int, int] = {}
        current = 0
        previous_source = None
        for doc in ordered:
            source = str(doc.metadata.get("source", ""))
            if source != previous_source:
                previous_source = source
                current = 0  # a new file starts a new chapter sequence
            parsed = chapter_of_text(doc.page_content)
            if parsed:
                current = parsed
            chapters[id(doc)] = current
        logger.debug("narrative index: %d chunks, chapters up to %d", len(ordered), current)
        return cls(documents=ordered, chapters=chapters)

    # --------------------------------------------------------------- queries
    def chapter_for(self, document: Any) -> int:
        return self.chapters.get(id(document), 0)

    def first_occurrence(
        self,
        name: str,
        aliases: Sequence[str] | None = None,
        subject: str | None = None,
        titles: Sequence[str] | None = None,
        meeting: str = "mention",
    ) -> Optional[Occurrence]:
        """First chunk mentioning ``name`` (optionally together with ``subject``).

        Distinctive aliases (小郡主 / 洪夫人 / 绿衣女郎) are as strong as the proper
        name and take part in the primary scan.  Generic titles (公主 / 夫人) are only
        a fallback: they are mentioned long before the character actually meets the
        protagonist, which is exactly the 建宁公主 case (mentioned as 公主 in
        chapter 4, meets 韦小宝 in chapter 21).

        ``meeting="introduced"`` additionally requires an introduction cue around the
        name (self-introduction, third-party introduction, or the character speaking),
        which approximates "正式相识" rather than "名字首次出现".
        """
        distinctive, generic = split_aliases(list(aliases or []))
        if titles:
            generic = list(generic) + [str(item) for item in titles if item]

        term_sets: List[List[str]] = [[name] + distinctive]
        if generic:
            term_sets.append(generic)

        if meeting == "introduced":
            for terms in term_sets:
                found = self._scan(terms, name, subject, require_intro=True)
                if found:
                    return found
        for terms in term_sets:
            found = self._scan(terms, name, subject, require_intro=False)
            if found:
                return found
        return None

    def _scan(
        self,
        terms: Sequence[str],
        name: str,
        subject: str | None,
        *,
        require_intro: bool,
    ) -> Optional[Occurrence]:
        for doc in self.documents:
            text = doc.page_content
            if subject and subject not in text:
                continue
            hit = next((term for term in terms if term and term in text), None)
            if not hit:
                continue
            if require_intro and not looks_like_introduction(text, hit):
                continue
            meta = doc.metadata
            return Occurrence(
                name=name,
                chapter=self.chapter_for(doc),
                volume=volume_of_source(str(meta.get("source", ""))),
                page=int(meta.get("page", 0) or 0),
                chunk_index=int(meta.get("chunk_index", 0) or 0),
                chunk_id=str(meta.get("chunk_id", "")),
                source=str(meta.get("source", "")),
                snippet=text[:120].replace("\n", " "),
                document=doc,
            )
        return None

    def cooccurrence_score(self, name: str, term: str) -> int:
        """How often ``name`` and ``term`` appear in the same chunk."""
        if not name or not term or name == term:
            return 0
        score = 0
        for doc in self.documents:
            text = doc.page_content
            if name in text and term in text:
                score += 1
        return score

    def timeline(self, names: Iterable[str]) -> List[Occurrence]:
        occurrences = []
        for name in names:
            found = self.first_occurrence(name)
            if found:
                occurrences.append(found)
        return sorted(occurrences, key=lambda item: item.order_key)

    def timeline_entities(
        self,
        entities: Sequence[Dict[str, Any]],
        subject: str | None = None,
        meeting: str = "mention",
    ) -> List[Occurrence]:
        """Build a timeline from ``{"name", "aliases", "titles"}`` records."""
        occurrences: List[Occurrence] = []
        for entity in entities:
            if isinstance(entity, str):
                name, aliases, titles = entity, [], []
            else:
                name = str(entity.get("name") or entity.get("entity") or "").strip()
                aliases = [str(item) for item in (entity.get("aliases") or []) if item]
                titles = [str(item) for item in (entity.get("titles") or []) if item]
            if not name:
                continue
            found = self.first_occurrence(
                name, aliases, subject=subject, titles=titles, meeting=meeting
            )
            if found:
                occurrences.append(found)
        return sorted(occurrences, key=lambda item: item.order_key)

    # ------------------------------------------------------------- utilities
    def annotate(self, documents: Sequence[Any]) -> None:
        """Attach ``chapter`` metadata to chunks (used in citations)."""
        for doc in documents:
            chapter = self.chapters.get(id(doc))
            if chapter:
                doc.metadata["chapter"] = chapter


def resolve_entity_aliases(
    index: NarrativeIndex,
    entities: Sequence[Dict[str, Any]],
    subject: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Clean up the LLM's entity list before it drives the timeline.

    Two problems observed in practice:

    * the planner sometimes returns the protagonist as an entity (韦小宝), which would
      make the timeline start with the hero;
    * the same alias can be claimed by two characters (建宁 got "小郡主", which really
      belongs to 沐剑屏), silently producing a wrong meeting chapter.

    Colliding aliases are assigned to the claimant that co-occurs with the alias most
    often in the corpus; ambiguous ones are dropped.
    """
    cleaned: List[Dict[str, Any]] = []
    seen_names: set = set()
    for entity in entities:
        if isinstance(entity, str):
            entity = {"name": entity}
        name = str(entity.get("name") or entity.get("entity") or "").strip()
        if not name or name == subject or name in seen_names:
            continue
        if name in GENERIC_TITLES:
            # "公主" / "夫人" on their own is a role, not a person: the planner
            # sometimes lists it as a separate entity, which would produce a bogus
            # early timeline entry (e.g. 公主 in chapter 4).
            continue
        seen_names.add(name)
        aliases = [str(item).strip() for item in (entity.get("aliases") or []) if str(item).strip()]
        titles = [str(item).strip() for item in (entity.get("titles") or []) if str(item).strip()]
        distinctive, generic = split_aliases(aliases)
        cleaned.append({
            "name": name,
            "aliases": distinctive,
            "titles": generic + titles,
        })

    # drop short forms that duplicate a longer entity ("剑屏" vs "沐剑屏")
    names = [item["name"] for item in cleaned]
    filtered: List[Dict[str, Any]] = []
    for entity in cleaned:
        name = entity["name"]
        shadowed = any(
            name != other and name in other and len(other) > len(name)
            for other in names
        )
        if not shadowed:
            filtered.append(entity)
    cleaned = filtered

    # resolve aliases claimed by more than one entity
    claims: Dict[str, List[int]] = {}
    for position, entity in enumerate(cleaned):
        for alias in entity["aliases"]:
            claims.setdefault(alias, []).append(position)

    for alias, positions in claims.items():
        if len(positions) < 2:
            continue
        scores = {
            position: index.cooccurrence_score(cleaned[position]["name"], alias)
            for position in positions
        }
        best = max(scores.values()) if scores else 0
        winners = [position for position, score in scores.items() if score == best and score > 0]
        for position in positions:
            if position not in winners:
                cleaned[position]["aliases"].remove(alias)
        if not winners:  # nobody is clearly associated — drop it everywhere
            for position in positions:
                if alias in cleaned[position]["aliases"]:
                    cleaned[position]["aliases"].remove(alias)

    return cleaned


PSEUDO_SPEAKER_RE = re.compile(r"([\u4e00-\u9fff]{2,4})(?=道[:：，。])")


def discover_entities(
    documents: Sequence[Any],
    subject: Optional[str],
    min_count: int = 3,
    limit: int = 40,
    max_documents: int = 2000,
) -> List[str]:
    """Find person names that co-occur with the subject, using the corpus itself.

    The query planner only knows the names its model remembers, so it happily leaves
    out characters (耶律燕 / 完颜萍 were missing from one run).  Two signals are
    combined: jieba's person-name tagging and the "名字+道：" speaker pattern, which
    catches rare surnames that the dictionary misses.  The caller can then ask the
    model to keep the ones that match the question (e.g. only women).

    ``max_documents`` bounds the jieba scan: POS tagging 30k+ chunks takes minutes,
    while the first couple of thousand chunks (reading order) already contain the
    main cast.
    """
    import jieba.posseg as pseg

    if not subject:
        return []
    counts: Dict[str, int] = {}
    surname = subject[0]
    scanned = 0
    for doc in documents:
        text = doc.page_content
        if subject not in text:
            continue
        scanned += 1
        if scanned > max_documents:
            break
        for word, flag in pseg.cut(text):
            if not flag.startswith("nr") or not 2 <= len(word) <= 4:
                continue
            if word == subject or subject in word or word.startswith(surname):
                continue  # 杨过心 / 杨大哥 / the subject itself
            if word in GENERIC_TITLES or word in STOPWORDS:
                continue
            counts[word] = counts.get(word, 0) + 1
        for word in PSEUDO_SPEAKER_RE.findall(text):
            if not 2 <= len(word) <= 4:
                continue
            if word == subject or subject in word or word.startswith(surname):
                continue
            if word in GENERIC_TITLES or word in STOPWORDS:
                continue
            counts[word] = counts.get(word, 0) + 1

    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    return [name for name, count in ordered if count >= min_count][:limit]


def extract_candidates(
    queries: Sequence[str],
    index: NarrativeIndex,
    limit: int = 10,
) -> List[str]:
    """Pull plausible entity names out of the expanded sub-queries.

    Sub-queries look like ``韦小宝 第一次 遇见 双儿``; the useful token is the
    proper noun.  A token is kept when it appears in the corpus, is not a generic
    word and is not already a substring of a longer accepted candidate.
    """
    seen: List[str] = []
    for query in queries:
        for token in re.split(r"[\s,，、/|]+", query or ""):
            token = token.strip(" 　.。:：;；!！?？\"'“”‘’()（）")
            if not 2 <= len(token) <= 8 or token in STOPWORDS:
                continue
            if any(token in existing or existing in token for existing in seen):
                continue
            if index.first_occurrence(token) is None:
                continue
            seen.append(token)
            if len(seen) >= limit:
                return seen
    return seen


def render_timeline(occurrences: Sequence[Occurrence], citation_of: Dict[str, int]) -> str:
    """Render the derived timeline as prompt-ready lines."""
    if not occurrences:
        return ""
    lines = []
    for position, item in enumerate(occurrences, start=1):
        marks = citation_of.get(item.chunk_id)
        citation = f" [{marks}]" if marks else ""
        location = f"第{item.chapter}回" if item.chapter else f"第{item.page}页"
        lines.append(
            f"{position}. {item.name}：{location}（{item.source} 第{item.page}页）{citation}"
        )
    return "\n".join(lines)
