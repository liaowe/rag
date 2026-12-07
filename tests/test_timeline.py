"""Offline tests for the narrative timeline (chapters + first appearance)."""

import unittest

from langchain_core.documents import Document

from bilingual_rag.timeline import (
    NarrativeIndex,
    cn_to_int,
    extract_candidates,
    render_timeline,
)


def doc(text, source="book(一).pdf", page=1, index=0, chunk_id=None):
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "page": page,
            "chunk_index": index,
            "chunk_id": chunk_id or f"{source}-{page}-{index}",
        },
    )


class ChineseNumeralTest(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(cn_to_int("一"), 1)
        self.assertEqual(cn_to_int("十"), 10)
        self.assertEqual(cn_to_int("二十三"), 23)
        self.assertEqual(cn_to_int("三十七"), 37)
        self.assertEqual(cn_to_int(""), 0)


class ChapterPropagationTest(unittest.TestCase):
    def setUp(self):
        self.docs = [
            doc("第一回 楔子\n韦小宝出生。", page=1),
            doc("继续讲述，没有回目。", page=2, index=1),
            doc("第二回 进宫\n韦小宝进宫。", page=3, index=2),
            doc("又一段没有回目的正文。", page=4, index=3),
        ]
        self.index = NarrativeIndex.build(self.docs)

    def test_chapter_carried_forward(self):
        self.assertEqual(self.index.chapter_for(self.docs[0]), 1)
        self.assertEqual(self.index.chapter_for(self.docs[1]), 1)
        self.assertEqual(self.index.chapter_for(self.docs[2]), 2)
        self.assertEqual(self.index.chapter_for(self.docs[3]), 2)

    def test_annotate_adds_metadata(self):
        self.index.annotate(self.docs)
        self.assertEqual(self.docs[3].metadata["chapter"], 2)


class FirstOccurrenceTest(unittest.TestCase):
    def setUp(self):
        self.docs = [
            doc("第一回 韦小宝遇到公主。", source="book(一).pdf", page=1),
            doc("第二回 小郡主出场，韦小宝与她相识。", source="book(一).pdf", page=2),
            doc("第十回 建宁公主登场。", source="book(二).pdf", page=10),
            doc("第三回 方怡出现。", source="book(一).pdf", page=5),
            doc("第十回 苏荃以洪夫人身份出现。", source="book(二).pdf", page=11),
        ]
        self.index = NarrativeIndex.build(self.docs)

    def test_proper_name_wins_over_title_alias(self):
        # "建宁公主" appears in chapter 10; the title "公主" appears much earlier in
        # chapter 1, but that is a mention, not a meeting.
        found = self.index.first_occurrence("建宁", aliases=["公主"])
        self.assertIsNotNone(found)
        self.assertEqual(found.chapter, 10)
        self.assertIn("建宁公主", found.snippet)

    def test_alias_used_when_proper_name_absent(self):
        docs = [doc("第一回 洪夫人现身。", page=1), doc("第二回 洪夫人说话。", page=2)]
        index = NarrativeIndex.build(docs)
        found = index.first_occurrence("苏荃", aliases=["洪夫人"])
        self.assertIsNotNone(found)
        self.assertEqual(found.chapter, 1)

    def test_subject_cooccurrence_required(self):
        docs = [
            doc("第一回 建宁公主出场，独自站着。", page=1),
            doc("第五回 韦小宝见到建宁公主。", page=5),
        ]
        index = NarrativeIndex.build(docs)
        found = index.first_occurrence("建宁", subject="韦小宝")
        self.assertEqual(found.chapter, 5)

    def test_timeline_entities_sorted_by_reading_order(self):
        occurrences = self.index.timeline_entities([
            {"name": "建宁", "aliases": ["公主"]},
            {"name": "方怡"},
            {"name": "苏荃", "aliases": ["洪夫人"]},
        ])
        names = [item.name for item in occurrences]
        self.assertEqual(names, ["方怡", "建宁", "苏荃"])

    def test_scope_restriction_ignores_other_books(self):
        docs = self.docs + [doc("第一回 建宁无关书。", source="other.pdf", page=1)]
        index = NarrativeIndex.build(docs, sources=["book(一).pdf", "book(二).pdf"])
        sources = {item.metadata.get("source") for item in index.documents}
        self.assertEqual(sources, {"book(一).pdf", "book(二).pdf"})

    def test_candidate_extraction(self):
        index = self.index
        names = extract_candidates(["韦小宝 第一次 遇见 方怡", "韦小宝 遇见 苏荃", "顺序"], index)
        self.assertIn("方怡", names)
        self.assertIn("苏荃", names)
        self.assertNotIn("韦小宝", names)  # stopword
        self.assertNotIn("顺序", names)

    def test_render_timeline_marks_citations(self):
        occurrences = self.index.timeline_entities([{"name": "方怡"}, {"name": "苏荃", "aliases": ["洪夫人"]}])
        citation_of = {occurrences[0].chunk_id: 2, occurrences[1].chunk_id: 5}
        text = render_timeline(occurrences, citation_of)
        self.assertIn("方怡", text)
        self.assertIn("第3回", text)
        self.assertIn("[2]", text)
        self.assertIn("第10回", text)
        self.assertIn("[5]", text)


class MissingEntityTest(unittest.TestCase):
    def test_unknown_entity_returns_none(self):
        index = NarrativeIndex.build([doc("第一回 只有韦小宝。")])
        self.assertIsNone(index.first_occurrence("不存在的人"))


class ResolveAliasesTest(unittest.TestCase):
    def setUp(self):
        self.docs = [
            doc("第一回 公主在御花园。", page=1),
            doc("第二回 韦小宝见到小郡主，也见到沐剑屏。", page=2, index=1),
            doc("第三回 韦小宝与建宁公主说话。", page=3, index=2),
        ]
        self.index = NarrativeIndex.build(self.docs)

    def test_subject_and_generic_role_entities_are_dropped(self):
        from bilingual_rag.timeline import resolve_entity_aliases

        entities = [
            {"name": "韦小宝", "aliases": []},
            {"name": "公主", "aliases": []},
            {"name": "建宁", "aliases": ["建宁公主"], "titles": ["公主"]},
        ]
        cleaned = resolve_entity_aliases(self.index, entities, subject="韦小宝")
        names = [item["name"] for item in cleaned]
        self.assertEqual(names, ["建宁"])

    def test_ambiguous_alias_goes_to_the_cooccurring_entity(self):
        from bilingual_rag.timeline import resolve_entity_aliases

        entities = [
            {"name": "建宁", "aliases": ["小郡主", "建宁公主"]},
            {"name": "沐剑屏", "aliases": ["小郡主"]},
        ]
        cleaned = resolve_entity_aliases(self.index, entities, subject="韦小宝")
        by_name = {item["name"]: item for item in cleaned}
        self.assertNotIn("小郡主", by_name["建宁"]["aliases"])
        self.assertIn("小郡主", by_name["沐剑屏"]["aliases"])

    def test_short_name_shadowed_by_longer_entity(self):
        from bilingual_rag.timeline import resolve_entity_aliases

        entities = [
            {"name": "沐剑屏", "aliases": []},
            {"name": "剑屏", "aliases": []},
        ]
        cleaned = resolve_entity_aliases(self.index, entities, subject="韦小宝")
        self.assertEqual([item["name"] for item in cleaned], ["沐剑屏"])


class BookScopeTest(unittest.TestCase):
    def test_book_key_ignores_volume_suffix(self):
        from bilingual_rag.timeline import book_key

        self.assertEqual(book_key("a/神雕侠侣(一).pdf"), "神雕侠侣")
        self.assertEqual(book_key("a/神雕侠侣（四）.pdf"), "神雕侠侣")
        self.assertEqual(book_key("a/鹿鼎记.pdf"), "鹿鼎记")

    def test_sources_for_books_expands_all_volumes(self):
        from bilingual_rag.timeline import sources_for_books

        all_sources = [
            "a/神雕侠侣(一).pdf", "a/神雕侠侣(二).pdf", "a/神雕侠侣(三).pdf",
            "a/碧血剑(上).pdf", "a/鹿鼎记(一).pdf",
        ]
        scoped = sources_for_books(["a/神雕侠侣(二).pdf"], all_sources)
        self.assertEqual(
            scoped,
            ["a/神雕侠侣(一).pdf", "a/神雕侠侣(二).pdf", "a/神雕侠侣(三).pdf"],
        )

    def test_kinship_alias_is_generic(self):
        from bilingual_rag.timeline import split_aliases

        distinctive, titles = split_aliases(["姑姑", "龙姑娘"])
        self.assertIn("姑姑", titles)
        self.assertIn("龙姑娘", distinctive)

    def test_discover_entities_from_corpus(self):
        from bilingual_rag.timeline import discover_entities

        docs = [
            doc("杨过见到郭芙，郭芙笑了。", page=i, index=i) for i in range(1, 4)
        ] + [
            doc("杨过与小龙女练剑。", page=10 + i, index=i) for i in range(1, 4)
        ]
        names = discover_entities(docs, "杨过", min_count=2)
        self.assertIn("郭芙", names)
        self.assertIn("小龙女", names)
        self.assertNotIn("杨过", names)


class MeetingModeTest(unittest.TestCase):
    def setUp(self):
        self.docs = [
            doc("第一回 程英在旁边站着，杨过没有理她。", page=1),
            doc("第五回 杨过问起，郭芙道：“这是程英姑娘。”", page=2, index=1),
        ]
        self.index = NarrativeIndex.build(self.docs)

    def test_mention_mode_uses_first_mention(self):
        found = self.index.first_occurrence("程英", subject="杨过", meeting="mention")
        self.assertEqual(found.chapter, 1)

    def test_introduced_mode_requires_introduction(self):
        found = self.index.first_occurrence("程英", subject="杨过", meeting="introduced")
        self.assertEqual(found.chapter, 5)

    def test_introduced_mode_falls_back_to_mention(self):
        docs = [doc("第一回 程英在旁边站着，杨过没有理她。", page=1)]
        index = NarrativeIndex.build(docs)
        found = index.first_occurrence("程英", subject="杨过", meeting="introduced")
        self.assertIsNotNone(found)
        self.assertEqual(found.chapter, 1)

    def test_speaker_counts_as_acquaintance(self):
        docs = [doc("第三回 杨过问她，程英道：“我不知道。”", page=3)]
        index = NarrativeIndex.build(docs)
        found = index.first_occurrence("程英", subject="杨过", meeting="introduced")
        self.assertEqual(found.chapter, 3)


if __name__ == "__main__":
    unittest.main()
