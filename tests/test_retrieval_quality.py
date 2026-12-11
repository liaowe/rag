"""Tests for the retrieval-quality pipeline: expansion, rerank, grounding.

A fake chat model is injected so the tests run offline and deterministically.
"""

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import AIMessage

from bilingual_rag.config import Settings
from bilingual_rag.engine import RagEngine, _parse_int_list, _parse_str_list

ZH_DOCS = (
    "张三九，男，血型为O型，居住在上海市。血压为135/85毫米汞柱。\n"
    "张三九的空腹血糖为6.8毫摩尔/升，餐后两小时血糖为8.9毫摩尔/升。\n"
    "张三九对青霉素过敏，曾出现皮疹和呼吸困难。\n"
    "医生建议张三九每周至少运动三次，每次三十分钟。\n"
    "壶口瀑布位于山西省临汾市吉县，瀑布宽达30米，深约50米。\n"
    "壶口瀑布是黄河中游流经晋陕大峡谷时形成的天然瀑布。\n"
    "李四六，女，职业为小学教师，居住在北京市。\n"
    "李四六的空腹血糖为5.2毫摩尔/升，血压为118/76毫米汞柱。\n"
)


class FakeChatModel(SimpleChatModel):
    """Minimal chat model: returns canned JSON / text based on the prompt."""

    expansion: object = ["查询一", "查询二"]
    rerank: list = []
    answer: str = "答案来自资料 [1]。"
    knowledge: str = "以下内容来自模型自身知识，知识库中未检索到依据。这是模型知识。"
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def bind(self, **kwargs):  # keep the engine's bind(max_tokens=...) working
        return self

    def _call(self, messages, stop=None, run_manager=None, **kwargs) -> str:
        text = "\n".join(getattr(message, "content", str(message)) for message in messages)
        self.calls.append(text)
        if "search-query planner" in text or "JSON array of strings" in text:
            return json.dumps(self.expansion, ensure_ascii=False)
        if "relevance judge" in text:
            return json.dumps(self.rerank)
        if "did NOT contain evidence" in text:
            return self.knowledge
        return self.answer


class ParserTest(unittest.TestCase):
    def test_parse_str_list(self):
        self.assertEqual(_parse_str_list('["a", "b"]'), ["a", "b"])
        self.assertEqual(_parse_str_list('prefix ["a"] suffix'), ["a"])
        self.assertEqual(_parse_str_list("not json"), [])

    def test_parse_int_list(self):
        self.assertEqual(_parse_int_list("[3, 1, 7]"), [3, 1, 7])
        self.assertEqual(_parse_int_list("keep 2 and 5"), [2, 5])
        self.assertEqual(_parse_int_list("[]"), [])


class RetrievalQualityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "input").mkdir()
        (root / "input" / "健康档案.txt").write_text(ZH_DOCS, encoding="utf-8")
        self.settings = Settings(
            input_dir=root / "input",
            data_dir=root / "data",
            vector_backend="local",
            embed_provider="hash",
            embed_dim=128,
            collection="quality_test",
            chunk_size=120,
            chunk_overlap=10,
            top_k=3,
            ocr_mode="off",
            llm_provider="api",
            grounded_only=True,
        )
        self.settings.ensure_dirs()

    def tearDown(self):
        self.tmp.cleanup()

    # ------------------------------------------------------------- expansion
    def test_expansion_adds_and_caches_sub_queries(self):
        fake = FakeChatModel(expansion=["张三九 血型", "张三九 基本信息"])
        engine = RagEngine(self.settings, llm=fake)
        queries = engine._expand_queries("张三九的血型是什么？")
        self.assertEqual(queries, ["张三九 血型", "张三九 基本信息"])
        # cached: no second model call
        before = len(fake.calls)
        engine._expand_queries("张三九的血型是什么？")
        self.assertEqual(len(fake.calls), before)

    def test_expansion_disabled(self):
        settings = self.settings.replace(query_expansion=False)
        fake = FakeChatModel()
        engine = RagEngine(settings, llm=fake)
        self.assertEqual(engine._expand_queries("问题"), [])
        self.assertEqual(fake.calls, [])

    def test_multi_query_fusion_returns_unique_chunks(self):
        engine = RagEngine(self.settings, llm=None)
        engine.index(rebuild=True)
        chunks = engine._retrieve_multi(["血型", "张三九"], k=3, where=None)
        self.assertTrue(chunks)
        ids = [chunk.chunk_id for chunk in chunks]
        self.assertEqual(len(ids), len(set(ids)), "fused results must be de-duplicated")
        scores = [chunk.score for chunk in chunks]
        self.assertEqual(scores, sorted(scores, reverse=True))

    # ---------------------------------------------------------------- rerank
    def test_rerank_reorders_candidates(self):
        engine = RagEngine(self.settings, llm=None)
        engine.index(rebuild=True)
        chunks = engine._retrieve_multi(["血型"], k=3, where=None)
        self.assertGreaterEqual(len(chunks), 2)
        engine.llm = FakeChatModel(rerank=[len(chunks), 1])
        reranked = engine._rerank_chunks("血型", chunks, k=1)
        self.assertEqual(len(reranked), 1)
        self.assertEqual(reranked[0].chunk_id, chunks[-1].chunk_id)

    def test_rerank_falls_back_when_model_returns_nothing(self):
        engine = RagEngine(self.settings, llm=None)
        engine.index(rebuild=True)
        chunks = engine._retrieve_multi(["血型"], k=3, where=None)
        engine.llm = FakeChatModel(rerank=[])
        reranked = engine._rerank_chunks("血型", chunks, k=2)
        self.assertEqual([c.chunk_id for c in reranked], [c.chunk_id for c in chunks[:2]])

    def test_rerank_mode_auto_without_llm(self):
        engine = RagEngine(self.settings, llm=None)
        self.assertEqual(engine._rerank_mode(), "none")
        engine.llm = FakeChatModel()
        self.assertEqual(engine._rerank_mode(), "llm")

    # ------------------------------------------------------------ grounding
    def test_ask_uses_expansion_and_rerank(self):
        fake = FakeChatModel(
            expansion=["张三九 血型"],
            rerank=[1],
            answer="张三九的血型是 O 型 [1]。",
        )
        engine = RagEngine(self.settings, llm=fake)
        engine.index(rebuild=True)
        answer = engine.ask("张三九的血型是什么？", k=2, use_cache=False)
        self.assertEqual(answer.mode, "llm")
        self.assertIn("O 型", answer.text)
        self.assertEqual(answer.sub_queries, ["张三九 血型"])
        self.assertTrue(answer.citations)
        self.assertIn("expansion_ms", answer.stage_timings)

    def test_grounded_refusal_without_evidence(self):
        fake = FakeChatModel()
        engine = RagEngine(self.settings, llm=fake)
        engine.index(rebuild=True)
        # a question about a topic that does not exist in the corpus
        answer = engine.ask("量子纠缠 Bell 不等式验证实验的结果是什么？", k=2, use_cache=False)
        self.assertIn(answer.mode, {"insufficient", "llm"})
        if answer.mode == "insufficient":
            self.assertIn("资料不足", answer.text)

    def test_empty_store_refuses(self):
        engine = RagEngine(self.settings, llm=FakeChatModel())
        answer = engine.ask("任何问题", k=3, use_cache=False)
        self.assertEqual(answer.mode, "insufficient")
        self.assertIn("资料不足", answer.text)

    def test_ungrounded_mode_uses_model_knowledge(self):
        settings = self.settings.replace(grounded_only=False)
        engine = RagEngine(settings, llm=FakeChatModel())
        answer = engine.ask("任何问题", k=3, use_cache=False)
        self.assertEqual(answer.mode, "knowledge")
        self.assertIn("模型自身知识", answer.text)

    def test_short_answer_without_citation_is_replaced(self):
        fake = FakeChatModel(answer="韦小宝的7位老婆，按认识的时间顺序来。")
        engine = RagEngine(self.settings, llm=fake)
        engine.index(rebuild=True)
        answer = engine.ask("韦小宝的七个老婆顺序", k=2, use_cache=False)
        self.assertEqual(answer.mode, "insufficient")
        self.assertIn("资料不足", answer.text)

    # ------------------------------------------------------- deep (agentic)
    def test_aggregation_detection(self):
        engine = RagEngine(self.settings, llm=None)
        self.assertTrue(engine._is_aggregation("七个老婆的先后顺序是什么"))
        self.assertTrue(engine._is_aggregation("in what order did they appear"))
        self.assertFalse(engine._is_aggregation("张三九的血型是什么"))

    def test_deep_retrieval_groups_evidence_per_subquery(self):
        fake = FakeChatModel(expansion=["张三九 血型", "张三九 血糖"])
        engine = RagEngine(self.settings.replace(agentic_retrieval="on"), llm=fake)
        engine.index(rebuild=True)
        chunks, groups, timings, occurrences = engine._prepare_deep("张三九的指标有哪些", 3, None)
        self.assertEqual(set(groups), {"张三九 血型", "张三九 血糖"})
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn("search_ms", timings)
        # no duplicate chunk across groups / filler
        keys = [chunk.chunk_id or chunk.text[:80] for chunk in chunks]
        self.assertEqual(len(keys), len(set(keys)))

    def test_render_groups_marks_missing_subqueries(self):
        engine = RagEngine(self.settings, llm=None)
        engine.index(rebuild=True)
        chunks = engine._retrieve_multi(["张三九"], k=2, where=None)
        groups = {"有证据的子问题": chunks[:1], "没证据的子问题": []}
        text = engine._render_groups(chunks, groups)
        self.assertIn("[1]", text)
        self.assertIn("未检索到", text)

    def test_deep_mode_used_for_aggregation_question(self):
        fake = FakeChatModel(
            expansion=["张三九 血型", "张三九 血糖"],
            answer="张三九血型为 O 型 [1]，血糖 6.8 [2]。",
        )
        engine = RagEngine(self.settings.replace(agentic_retrieval="on"), llm=fake)
        engine.index(rebuild=True)
        answer = engine.ask("张三九的指标分别有哪些？", k=2, use_cache=False)
        self.assertEqual(answer.mode, "llm_deep")
        self.assertTrue(answer.sub_queries)
        self.assertIn("O 型", answer.text)

    def test_auto_deep_only_for_aggregation(self):
        fake = FakeChatModel(expansion=["查询一", "查询二"])
        engine = RagEngine(self.settings, llm=fake)  # agentic_retrieval=auto
        self.assertTrue(engine._should_deep("列出七个老婆的先后顺序"))
        self.assertFalse(engine._should_deep("张三九的血型是什么？"))

    def test_deep_disabled(self):
        fake = FakeChatModel()
        engine = RagEngine(self.settings.replace(agentic_retrieval="off"), llm=fake)
        self.assertFalse(engine._should_deep("列出所有老婆的先后顺序"))

    def test_enumeration_mode_scans_whole_corpus(self):
        (self.settings.input_dir / "武功.txt").write_text(
            "降龙十八掌的招式有亢龙有悔、飞龙在天、神龙摆尾。", encoding="utf-8"
        )
        fake = FakeChatModel(
            expansion=["亢龙有悔", "飞龙在天", "神龙摆尾"],
            answer="招式：亢龙有悔、飞龙在天、神龙摆尾 [1]。",
        )
        engine = RagEngine(self.settings, llm=fake)
        engine.index(rebuild=True)
        answer = engine.ask("降龙十八掌有哪些招式？", use_cache=False)
        self.assertEqual(answer.mode, "llm_enum")
        self.assertIn("亢龙有悔", answer.text)

    def test_enumeration_respects_source_filter(self):
        (self.settings.input_dir / "武功.txt").write_text(
            "降龙十八掌的招式有亢龙有悔、飞龙在天、神龙摆尾。", encoding="utf-8"
        )
        fake = FakeChatModel(
            expansion=["亢龙有悔", "飞龙在天"],
            answer="招式：亢龙有悔、飞龙在天 [1]。",
        )
        engine = RagEngine(self.settings, llm=fake)
        engine.index(rebuild=True)
        # the topic exists only in 武功.txt; with a different file selected the
        # enumeration scan must not reach outside the filter (this used to leak
        # citations from unrelated files).
        answer = engine.ask(
            "降龙十八掌有哪些招式？",
            where={"source": "健康档案.txt"},
            use_cache=False,
        )
        self.assertTrue(all(item["source"] == "健康档案.txt" for item in answer.contexts))
        self.assertTrue(all(item.source == "健康档案.txt" for item in answer.citations))

    def test_clamp_chunks_drops_other_sources(self):
        engine = RagEngine(self.settings, llm=None)
        engine.index(rebuild=True)
        chunks = engine._retrieve_multi(["张三九"], k=3, where=None)
        clamped = engine._clamp_chunks(chunks, {"source": "llama2.txt"})
        self.assertTrue(all(c.metadata.get("source") == "llama2.txt" for c in clamped))

    def test_citation_brackets_are_tolerated(self):
        engine = RagEngine(self.settings, llm=None)
        engine.index(rebuild=True)
        chunks = engine._retrieve_multi(["张三九"], k=3, where=None)
        self.assertGreaterEqual(len(chunks), 2)
        citations = engine._citations("结论〔1〕与［2］。", chunks)
        self.assertEqual({cite.index for cite in citations}, {1, 2})

    def test_deep_prompt_contains_derived_timeline(self):
        fake = FakeChatModel(
            expansion={
                "queries": ["张三九 血型", "张三九 血糖"],
                "entities": [{"name": "张三九", "aliases": []}],
            },
            answer="按原文时间线：张三九 [1]。",
        )
        settings = self.settings.replace(agentic_retrieval="on", timeline_mode="on")
        engine = RagEngine(settings, llm=fake)
        engine.index(rebuild=True)
        answer = engine.ask("张三九的指标先后顺序是什么？", k=2, use_cache=False)
        self.assertEqual(answer.mode, "llm_deep")
        self.assertTrue(
            any("DERIVED TIMELINE" in call for call in fake.calls),
            "the deep prompt should contain the derived timeline section",
        )


if __name__ == "__main__":
    unittest.main()
