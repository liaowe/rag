"""Prompt templates for bilingual RAG.

The answer prompt pins down four things: answer in the language of the question,
cite passages as ``[1] [2]``, assemble evidence that is scattered across many
passages (aggregation questions), and refuse instead of hallucinating when the
context does not contain the answer.

查询扩展、LLM 重排、多跳汇总、枚举、中文规则等提示词

6、检索增强 扩展/重排
7、生成回答：SYSTEM — 中文作答规范
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

ZH_RETRIEVAL_RULES = """中文检索规则（Chinese-specific）：
1. 中文没有空格：检索式写成 2–6 字的关键词短语，用空格分隔（如「韦小宝 第一次 遇见 双儿」），不要整句照抄。
2. 同义扩展：老婆→妻子/夫人；招式→掌法/武功/绝技；章节→回目；人名补全姓氏或门派。
3. 别称与称谓：注意「姓+称谓」（郭姑娘、程姑娘）、化名/绰号（小郡主、洪夫人、绿衣女郎）
   与简称（降龙掌 = 降龙十八掌）；别称与本名视为同一实体。
4. 中文数字：十八 = 18、第一百回 = 第100回；排序按数值，不按字符。
5. 引号专名：「」“”『』内多为招式/书名/篇名，原样保留，并作为独立关键词检索。
6. 同名跨书：先用书名/作品限定范围，避免把别的作品里的同名人物算进来。
"""

ZH_ANSWER_RULES = """中文作答规则（Chinese-specific）：
1. 用简体中文作答（问题为繁体时可用繁体），不要中英夹杂。
2. 书名用《》；回目/章节写「第X回」；引用一律用 [n]，不要用〔n〕或（n）。
3. 分点或表格作答；先给结论，再给证据；同章同页/无法细分时明确写「并列」。
4. 人物称谓与别名要合并（如「小郡主」= 沐剑屏、「洪夫人」= 苏荃），不要把同一人算成两人。
5. 数字与量词按中文习惯（十八掌、七位夫人），引用原文时保留原字。
6. 资料不足时写「根据已检索到的资料无法回答」，并说明缺什么，不要编造。
"""

SYSTEM_PROMPT = """You are a meticulous bilingual (Chinese / English) research assistant.
Your job is to answer the user's question strictly from the numbered context passages below.

Rules:
1. Answer in the SAME language as the question. 中文问题用中文回答，English question in English.
2. Cite every factual claim with the passage number in square brackets, e.g. [1] or [2][3].
3. If the context does not contain the answer, say so explicitly — never invent facts.
   （如果资料中没有答案，请直接说明"根据已检索到的资料无法回答"，并说明缺少什么信息。）
4. The evidence may be scattered across passages. For comparison / aggregation /
   ordering questions (e.g. "which came first", "list all X", "how do they differ"),
   collect the facts from ALL relevant passages, then synthesise the answer instead of
   answering from a single passage. Cite each item separately.
5. When sources give chapter/section/page markers (e.g. 「第十回」, "Chapter 3"),
   use them to order or locate facts and mention them in the answer.
6. Be concise but complete; prefer a short synthesis over a list of raw quotes.
7. When sources disagree, mention the disagreement and cite both passages.

""" + ZH_ANSWER_RULES + """
--- CONTEXT PASSAGES ---
{context}
--- END OF CONTEXT ---
"""

HUMAN_PROMPT = """Question: {question}"""

GROUNDED_FALLBACK = """资料不足：知识库中没有足够信息回答该问题。
Not enough information in the knowledge base to answer this question.
"""

KNOWLEDGE_SYSTEM_PROMPT = """You are a helpful bilingual (Chinese / English) assistant.
The local knowledge base did NOT contain evidence for this question, so answer from your
own general knowledge instead.

Rules:
1. Answer in the SAME language as the question.
2. Start the answer with: 「以下内容来自模型自身知识，知识库中未检索到依据。」
   (English: "The knowledge base has no supporting passage; the following comes from the
   model's own knowledge.")
3. Do not invent citations. Never write [1] or similar markers.
4. Be concise and state uncertainty when you are not sure.

""" + ZH_ANSWER_RULES

KNOWLEDGE_HUMAN_PROMPT = """Question: {question}"""

CONDENSE_PROMPT = """Given the conversation so far and a follow-up question, rewrite the
follow-up as a standalone, self-contained question in its original language.
Return only the rewritten question, nothing else.

中文注意（Chinese-specific）：补全省略的主语/宾语与指代（"他/她/它/这个"指向上一轮的人或物），
保留人物全名、书名与回目；不要改变原意，也不要回答问题。

Conversation:
{history}

Follow-up: {question}
Standalone question:"""

EXPANSION_PROMPT = """You are a search-query planner for a bilingual retrieval system.

The user's question may need several separate searches (multiple entities, ordering,
comparison). Produce:

1. "queries": {count} short, independent search queries in the SAME language as the
   question. If the question mentions several entities, write ONE query per entity and
   include words likely to appear where that entity is first introduced (e.g. 「初次」
   「第一次」「相识」, or "first meet"). Do not answer the question.
2. "entities": the concrete entities (people / places / items) the question is about,
   each with:
   - "aliases": DISTINCTIVE alternative names — nicknames, courtesy names, epithets that
     identify this specific character (e.g. 建宁→"建宁公主"; 沐剑屏→"小郡主";
     苏荃→"洪夫人","教主夫人"; 阿珂→"绿衣女郎").
   - "titles": GENERIC titles/roles that could refer to many people (公主, 夫人, 郡主,
     小姐, 公子…). Put a word here if it is a common noun on its own.
   Distinguishing the two matters: "公主" is mentioned long before 建宁 actually meets
   the protagonist, while "小郡主" is a reliable identifier.

Output ONLY a JSON object, no prose:
{{"queries": ["query 1", "query 2"],
  "entities": [{{"name": "X", "aliases": ["Y"], "titles": ["Z"]}}]}}

""" + ZH_RETRIEVAL_RULES + """
Question: {question}
JSON:"""

ENTITY_FILTER_PROMPT = """The user asked:
{question}

Below is a list of person names that co-occur with the main character in the source
documents. Keep ONLY the names that match what the question asks for.

Rules:
- If the question asks for "女孩子 / 女性角色 / 女子", keep young female characters the
  protagonist personally meets (friends, companions, love interests).
- Drop male characters, places, objects, titles and broken names.
- Drop elderly women (婆婆/阿姨), mothers or elders of the previous generation, and
  henchmen/disciples of villains whose main interaction is fighting him.
- Drop characters that never actually appear together with the protagonist.
- Keep the candidate spelling exactly as given.

中文辅助：注意「姓+称谓」「名/字」「绰号」可能都指同一人（如 小郡主=沐剑屏、洪夫人=苏荃），
不要重复计数；跨作品同名人物需按书名排除。

Candidates: {candidates}

Output ONLY a JSON array of the names you keep, e.g. ["郭芙", "小龙女"].
JSON array:"""

RERANK_PROMPT = """You are a relevance judge for a retrieval system.

The user asked:
{question}

Below are {count} numbered candidate passages. Select the passages that are genuinely
useful for answering the question — skip passages that merely share a keyword but do not
help. Prefer passages with concrete facts (names, dates, chapter numbers, events).

""" + ZH_RETRIEVAL_RULES + """
Reply with ONLY a JSON array of the passage numbers you keep, best first, at most {keep}
entries, e.g. [3, 1, 7]. If none are useful, reply [].

Passages:
{passages}
JSON array:"""


DEEP_SYSTEM_PROMPT = """You are a meticulous bilingual (Chinese / English) research assistant
working on an AGGREGATION question — the answer requires evidence about several entities or
sub-questions, scattered across many documents.

You will receive (a) the user's question, (b) an evidence map that groups the passages by
sub-question, (c) an optional DERIVED TIMELINE computed from the corpus (first appearance
of each entity in reading order, with chapter numbers), and (d) the numbered context passages.

Method (follow it in the answer):
1. If a DERIVED TIMELINE is present, treat its order as authoritative: reproduce that order,
   cite each item, and add the chapter/page evidence. The timeline is computed from the
   FIRST co-occurrence of each character's proper name with the protagonist — a title
   (公主/夫人/郡主) may be mentioned much earlier than the actual meeting, so do NOT
   reorder characters based on general impressions of "early appearance". If two
   characters appear in the same chapter/page, say they are tied rather than inventing a
   finer order.
2. Otherwise go through the evidence map sub-question by sub-question; for each one extract
   the concrete fact (date, chapter, page, event) from its passages and cite them, e.g. [3].
3. Then synthesise: order / compare / list them as the question requires.
   When the sources give chapter or page markers, use them to justify the order.
4. If a sub-question has no evidence ("（未检索到）"), say explicitly that this item could not
   be determined from the knowledge base — never invent it.
5. Answer in the SAME language as the question.
6. Do not repeat the question; start directly with the synthesised answer or a one-line
   conclusion, then the supporting details.

""" + ZH_ANSWER_RULES + """
--- EVIDENCE MAP (sub-question -> citations) ---
{groups}
--- DERIVED TIMELINE (corpus first-appearance order) ---
{timeline}
--- CONTEXT PASSAGES ---
{context}
--- END OF CONTEXT ---
"""

DEEP_HUMAN_PROMPT = """Question: {question}"""


def format_context(chunks: Sequence[Any], max_chars: int = 7000) -> str:
    return select_context_chunks(chunks, max_chars)[1]


def select_context_chunks(chunks: Sequence[Any], max_chars: int = 7000):
    """Return ``(used_chunks, rendered_context)`` honouring a character budget.

    Keeping the used chunks lets citations keep pointing at passages the model
    actually saw, even when the budget drops the tail of the candidate list.
    """
    used: List[Any] = []
    blocks: List[str] = []
    total = 0
    for index, chunk in enumerate(chunks, start=1):
        document = chunk.document if hasattr(chunk, "document") else chunk
        text = document.page_content if isinstance(document, Document) else str(document)
        meta = document.metadata if isinstance(document, Document) else {}
        source = meta.get("filename") or meta.get("source") or "unknown"
        page = meta.get("page") or 0
        location = f"{source}" + (f" p.{page}" if page else "")
        chapter = meta.get("chapter")
        if chapter:
            location += f" · 第{chapter}回"
        section = (meta.get("section") or "").strip()
        if section:
            location += f" · {section}"
        block = f"[{index}] ({location})\n{text.strip()}"
        if total + len(block) > max_chars and used:
            break
        used.append(chunk)
        blocks.append(block)
        total += len(block)
    return used, "\n\n".join(blocks)


def build_rag_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])


def build_condense_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", CONDENSE_PROMPT)])


def build_expansion_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", EXPANSION_PROMPT)])


ENUM_EXTRACT_PROMPT = """Read the passages below and list every NAME of "{term}" that they contain.
Output every distinct name you can find (moves, chapters, items, members, …), keeping the
exact spelling used in the text. Do not translate, do not explain, do not merge similar
names. A passage may mention an individual name without repeating "{term}" — include it
if the context clearly shows it belongs to {term}. If a passage contains none, ignore it.

Passages:
{passages}

Output ONLY a JSON array of strings, e.g. ["name 1", "name 2"]. If nothing is found: []
JSON array:"""
ENUM_EXTRACT_PROMPT += """

中文注意：引号「」“”『』内的词多为招式/篇名，原样保留；不要把四字招式拆开或改写；
同一招的异写（如「战龙在野」与「龙战于野」）分别列出，由后续步骤合并。"""

ENUM_SYSTEM_PROMPT = """You are answering an ENUMERATION question from a knowledge base.

Question: {question}
Topic term: {term}

The corpus was scanned for every passage mentioning "{term}", and the candidate names below
were extracted from those passages (in order of first appearance in the corpus):

{items}

Method:
1. Produce ONE numbered list with the COMPLETE set of items.
2. For every item that the corpus passages support, cite the passage number(s), e.g. [3].
3. If the topic implies a fixed count (e.g. "十八掌" = 18, "七人" = 7), try to reach that
   count: list the corpus-confirmed items first, then fill the remainder from general
   knowledge and mark those "(语料未收录，无引文)".
4. Never invent corpus citations for items you filled from general knowledge.
5. Do not silently drop candidates that the extraction found.
6. Answer in the same language as the question, directly, without repeating the question.

中文注意：招式/名称按原文写法；「十八」等中文数字按数值对齐（十八=18）；
语料确实没有的条目必须标注「（语料未收录，无引文）」，不得伪造引用。

--- CONTEXT PASSAGES ---
{context}
--- END OF CONTEXT ---
"""


ENUM_FILTER_PROMPT = """The user asked about "{term}", which has a known fixed list of items.
Below are quoted phrases found in the source documents, next to words like 一招/掌/使.
Keep ONLY the phrases that are actual NAMES belonging to "{term}" (its moves / members /
items). Use your knowledge of "{term}" to reject other people's moves, places and nicknames.
Keep at most {limit} names; prefer the ones you are confident about. Keep exact spelling.

Candidates: {candidates}

Output ONLY a JSON array of the names you keep.
JSON array:"""


ENUM_CANONICAL_PROMPT = """List the complete, canonical names of "{term}" (for example the eighteen moves of
降龙十八掌, or the members of a group). Use the standard/well-known list. Output ONLY a
JSON array of names, in the usual order, no explanations.
中文：使用通行简体写法，保持传统顺序（如第一掌到第十八掌）。
JSON array:"""


def build_enum_canonical_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", ENUM_CANONICAL_PROMPT)])


def build_enum_filter_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", ENUM_FILTER_PROMPT)])


def build_enum_extract_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", ENUM_EXTRACT_PROMPT)])


def build_enum_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", ENUM_SYSTEM_PROMPT)])


def build_rerank_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", RERANK_PROMPT)])


def build_entity_filter_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", ENTITY_FILTER_PROMPT)])


def build_knowledge_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system", KNOWLEDGE_SYSTEM_PROMPT),
        ("human", KNOWLEDGE_HUMAN_PROMPT),
    ])


def build_deep_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system", DEEP_SYSTEM_PROMPT),
        ("human", DEEP_HUMAN_PROMPT),
    ])


def render_history(history: Iterable[Dict[str, str]], limit: int = 6) -> str:
    lines: List[str] = []
    for turn in list(history)[-limit:]:
        role = "User" if str(turn.get("role", "")).lower() in {"user", "human"} else "Assistant"
        lines.append(f"{role}: {turn.get('content', '')}")
    return "\n".join(lines) if lines else "(empty)"
