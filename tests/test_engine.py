"""Chunking, BM25 and end-to-end engine tests (offline, local vector backend)."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from bilingual_rag.chunking import BilingualSplitter
from bilingual_rag.config import Settings
from bilingual_rag.engine import RagEngine
from bilingual_rag.retrieval.bm25 import BM25Index
from bilingual_rag.text_utils import token_count

ZH_TEXT = (
    "健康档案\n一、基本信息\n张三九，男，出生于1985年5月20日，目前39岁，职业为IT工程师。"
    "张三九的血型为O型，联系电话为138-1234-5678，居住在上海市浦东新区。\n"
    "二、医疗历史\n张三九在2005年被确诊为高血压，2010年被确诊为二型糖尿病，"
    "2017年被诊断为脂肪肝。他对青霉素有过敏反应，曾出现皮疹和呼吸困难。\n"
    "三、体检结果\n最近一次体检是在2024年8月15日，身高175厘米，体重78公斤，"
    "体重指数(BMI)为25.5。血压为135/85毫米汞柱，空腹血糖为6.8毫摩尔/升。\n"
    "四、医生建议\n建议每周至少进行三次中等强度的有氧运动，每次至少30分钟，"
    "并每三个月复查一次血压、血糖和血脂。\n"
)

EN_TEXT = (
    "Llama 2: Open Foundation and Fine-Tuned Chat Models\n"
    "In this work, we develop and release Llama 2, a collection of pretrained and "
    "fine-tuned large language models ranging in scale from 7 billion to 70 billion parameters. "
    "We are releasing variants of Llama 2 with 7B, 13B and 70B parameters. "
    "We also increased the size of the pretraining corpus by 40%, doubled the context length "
    "of the model, and adopted grouped-query attention (GQA). "
    "Llama 2-Chat is trained with supervised fine-tuning followed by reinforcement learning "
    "from human feedback (RLHF) using rejection sampling and PPO. "
)


def make_doc(text, **metadata):
    base = {
        "source": "test.pdf",
        "filename": "test.pdf",
        "doc_id": "doc1",
        "page": 1,
        "lang": "zh",
        "section": "",
    }
    base.update(metadata)
    return Document(page_content=text, metadata=base)


class ChunkingTest(unittest.TestCase):
    def setUp(self):
        self.splitter = BilingualSplitter(chunk_size=120, chunk_overlap=20, min_chunk_tokens=10)

    def test_chunks_have_metadata_and_ids(self):
        chunks, stats = self.splitter.split_documents([make_doc(ZH_TEXT)])
        self.assertGreater(len(chunks), 1)
        ids = {chunk.metadata["chunk_id"] for chunk in chunks}
        self.assertEqual(len(ids), len(chunks), "chunk ids must be unique")
        for chunk in chunks:
            self.assertIn("chunk_index", chunk.metadata)
            self.assertEqual(chunk.metadata["chunk_count"], len(chunks))
            self.assertTrue(chunk.page_content.startswith("[《test.pdf》"))

    def test_chunks_respect_size_budget(self):
        chunks, _ = self.splitter.split_documents([make_doc(EN_TEXT, lang="en")])
        for chunk in chunks:
            self.assertLessEqual(token_count(chunk.page_content), 120 * 1.8)

    def test_english_document_chunked_with_english_separators(self):
        chunks, _ = self.splitter.split_documents([make_doc(EN_TEXT, lang="en", source="l.pdf")])
        self.assertTrue(any("grouped-query" in chunk.page_content for chunk in chunks))

    def test_short_fragment_merged(self):
        splitter = BilingualSplitter(chunk_size=80, chunk_overlap=0, min_chunk_tokens=40)
        chunks, _ = splitter.split_documents([make_doc(ZH_TEXT)])
        self.assertTrue(all(token_count(chunk.page_content) >= 20 for chunk in chunks))

    def test_header_can_be_disabled(self):
        splitter = BilingualSplitter(chunk_size=100, chunk_overlap=10, add_context_header=False)
        chunks, _ = splitter.split_documents([make_doc(ZH_TEXT)])
        self.assertFalse(chunks[0].page_content.startswith("["))


class BM25Test(unittest.TestCase):
    def setUp(self):
        self.docs = [
            make_doc("张三九的血型为O型，居住在上海市。", chunk_id="a"),
            make_doc("Llama 2 has 7B, 13B and 70B parameter variants.", lang="en", chunk_id="b"),
            make_doc("医生的建议是每周运动三次。", chunk_id="c"),
        ]
        self.index = BM25Index(self.docs)

    def test_chinese_query(self):
        hits = self.index.search("血型是什么")
        self.assertTrue(hits)
        self.assertIn("血型", hits[0].document.page_content)

    def test_english_query(self):
        hits = self.index.search("parameter variants 70B")
        self.assertTrue(hits)
        self.assertIn("70B", hits[0].document.page_content)

    def test_metadata_filter(self):
        hits = self.index.search("血型", where={"lang": "en"})
        self.assertEqual(hits, [])

    def test_empty_query(self):
        self.assertEqual(self.index.search("   "), [])


class EngineEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        input_dir = root / "input"
        input_dir.mkdir()
        (input_dir / "健康档案.txt").write_text(ZH_TEXT, encoding="utf-8")
        (input_dir / "llama2.txt").write_text(EN_TEXT, encoding="utf-8")

        cls.settings = Settings(
            input_dir=input_dir,
            data_dir=root / "data",
            chroma_dir=root / "data" / "chroma",
            vector_backend="local",
            embed_provider="hash",
            embed_dim=256,
            collection="test_docs",
            chunk_size=120,
            chunk_overlap=20,
            top_k=4,
            use_mmr=True,
            neighbor_window=1,
        )
        cls.settings.ensure_dirs()
        cls.engine = RagEngine(cls.settings)
        cls.report = cls.engine.index(rebuild=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_index_report(self):
        self.assertEqual(self.report.files_indexed, 2)
        self.assertGreater(self.report.total_chunks, 2)
        self.assertEqual(self.report.chunks_added, self.report.total_chunks)

    def test_incremental_index_skips_unchanged(self):
        report = self.engine.index()
        self.assertEqual(report.files_indexed, 0)
        self.assertEqual(report.files_skipped, 2)

    def test_plan_marks_everything_unchanged(self):
        plan = self.engine.plan()
        self.assertEqual(len(plan), 2)
        self.assertTrue(all(item["action"] == "unchanged" for item in plan), plan)
        self.assertTrue(all(item["chunks_in_store"] > 0 for item in plan), plan)

    def test_plan_detects_changed_file(self):
        path = Path(self.tmp.name) / "input" / "健康档案.txt"
        original = path.read_text(encoding="utf-8")
        path.write_text(original + "\n新增：复诊时间 2025 年 3 月。", encoding="utf-8")
        try:
            plan = {item["source"]: item["action"] for item in self.engine.plan()}
            self.assertEqual(plan.get("健康档案.txt"), "changed")
        finally:
            path.write_text(original, encoding="utf-8")

    def test_progress_events(self):
        events = []
        self.engine.index(progress=events.append)
        phases = [event["phase"] for event in events]
        self.assertEqual(phases[0], "start")
        self.assertEqual(phases[-1], "done")
        self.assertIn("file", phases)
        self.assertTrue(all("total" in event for event in events if event["phase"] == "start"))
        report = events[-1]["report"]
        self.assertIn("per_file", report)

    def test_stats_report_languages(self):
        stats = self.engine.stats()
        self.assertEqual(stats["documents"], 2)
        self.assertGreaterEqual(stats["by_language"].get("zh", 0), 1)
        self.assertGreaterEqual(stats["by_language"].get("en", 0), 1)

    def test_chinese_search(self):
        hits = self.engine.search("张三九的血型是什么？", k=3)
        self.assertTrue(hits)
        self.assertTrue(any("O型" in hit.text or "血型" in hit.text for hit in hits))
        self.assertTrue(all(0.0 <= hit.score <= 1.01 for hit in hits))

    def test_english_search(self):
        hits = self.engine.search("How many parameters does Llama 2 have?", k=3)
        self.assertTrue(hits)
        self.assertTrue(any("70B" in hit.text or "70 billion" in hit.text for hit in hits))

    def test_language_filter(self):
        hits = self.engine.search("运动 建议", k=3, lang="en")
        for hit in hits:
            self.assertEqual(hit.lang, "en")

    def test_ask_chinese_returns_citations(self):
        answer = self.engine.ask("张三九的BMI是多少？", k=3)
        self.assertIn("25.5", answer.text)
        self.assertTrue(answer.citations)
        self.assertTrue(all(c.source for c in answer.citations))
        self.assertEqual(answer.mode, "extractive")

    def test_ask_english(self):
        answer = self.engine.ask("What corpus size increase did Llama 2 get?", k=3)
        self.assertIn("40%", answer.text)

    def test_answer_cache(self):
        question = "张三九的血压是多少？"
        first = self.engine.ask(question, k=3)
        second = self.engine.ask(question, k=3)
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)

    def test_no_result_question(self):
        answer = self.engine.ask("量子纠缠的贝尔不等式验证实验结果", k=2)
        self.assertTrue(answer.text)

    def test_streaming_events(self):
        events = list(self.engine.stream_answer("张三九的血型是什么？", k=2))
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[0], "citations")
        self.assertIn("done", kinds)
        text = "".join(e.get("text", "") for e in events if e["type"] == "token")
        self.assertTrue(text.strip())

    def test_delete_and_reindex(self):
        # adding a new file only indexes that file
        new_file = Path(self.tmp.name) / "input" / "notes.txt"
        new_file.write_text("新增笔记：患者对海鲜过敏，会出现轻度皮肤发痒。", encoding="utf-8")
        try:
            report = self.engine.index()
            self.assertEqual(report.files_indexed, 1)
            hits = self.engine.search("海鲜过敏", k=3)
            self.assertTrue(any("海鲜" in hit.text for hit in hits))
        finally:
            new_file.unlink()
            report = self.engine.index()
            self.assertEqual(report.files_removed, 1)


if __name__ == "__main__":
    unittest.main()
