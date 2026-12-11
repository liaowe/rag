"""Unit tests for the bilingual text helpers (no model or network needed)."""

import unittest

from bilingual_rag.text_utils import (
    clean_for_display,
    clean_ocr_text,
    collapse_cjk_spaces,
    detect_language,
    lexical_overlap,
    normalize_text,
    normalize_query,
    strip_context_header,
    token_count,
    tokenize,
)


class LanguageDetectionTest(unittest.TestCase):
    def test_chinese(self):
        self.assertEqual(detect_language("张三九的血型是O型，居住在上海市。"), "zh")

    def test_english(self):
        self.assertEqual(detect_language("Llama 2 is a collection of pretrained models."), "en")

    def test_mixed(self):
        text = "Llama 2 是一个预训练语言模型 family of pretrained and fine-tuned models."
        self.assertEqual(detect_language(text), "mixed")

    def test_empty(self):
        self.assertEqual(detect_language(""), "en")


class NormalizationTest(unittest.TestCase):
    def test_fullwidth_normalised(self):
        self.assertIn("ABC", normalize_text("ＡＢＣ"))

    def test_english_hyphen_wrap(self):
        self.assertIn("continue", normalize_text("We con-\ntinue the training run."))

    def test_chinese_wrapped_lines_joined(self):
        self.assertEqual(normalize_text("张三九的血型为\nO型"), "张三九的血型为O型")

    def test_paragraphs_preserved(self):
        text = normalize_text("第一段内容。\n\n第二段内容。")
        self.assertIn("\n\n", text)
        self.assertTrue(text.startswith("第一段"))

    def test_zero_width_removed(self):
        self.assertEqual(normalize_text("健康\u200b档案"), "健康档案")

    def test_page_number_lines_kept_by_normalizer(self):
        # page numbers are dropped by the loader, not the normaliser
        self.assertIn("42", normalize_text("正文内容。\n42"))


class TokenizerTest(unittest.TestCase):
    def test_chinese_tokens(self):
        tokens = tokenize("健康档案和医疗历史")
        self.assertIn("健康", tokens)
        self.assertIn("医疗", tokens)

    def test_english_lowercased_and_stopwords_removed(self):
        tokens = tokenize("The Llama models are pretrained")
        self.assertIn("llama", tokens)
        self.assertNotIn("the", tokens)

    def test_mixed_input(self):
        tokens = tokenize("Llama 2 支持中文和 English")
        self.assertIn("llama", tokens)
        self.assertTrue(any("中文" in token for token in tokens))

    def test_token_count_comparable(self):
        self.assertGreater(token_count("张三九的健康档案信息"), 5)
        self.assertGreater(token_count("a healthy medical record for the patient"), 5)

    def test_lexical_overlap(self):
        overlap = lexical_overlap(tokenize("血压 血糖"), tokenize("血糖偏高，血压正常"))
        self.assertGreater(overlap, 0.9)


class DisplayTest(unittest.TestCase):
    def test_clean_for_display_truncates(self):
        result = clean_for_display("x" * 100, 10)
        self.assertEqual(len(result), 10)
        self.assertTrue(result.endswith("…"))

    def test_strip_context_header(self):
        text = "[《健康档案.pdf》 · 第1页]\n张三九，男。"
        self.assertEqual(strip_context_header(text), "张三九，男。")

    def test_strip_without_header(self):
        self.assertEqual(strip_context_header("正文"), "正文")


class OcrCleanupTest(unittest.TestCase):
    def test_collapse_cjk_spaces(self):
        self.assertEqual(collapse_cjk_spaces("壶 口 瀑 布"), "壶口瀑布")
        self.assertEqual(collapse_cjk_spaces("你好 ， 世界 ！"), "你好，世界！")
        # Latin words keep their spaces
        self.assertEqual(collapse_cjk_spaces("Llama 2 models"), "Llama 2 models")

    def test_clean_ocr_text_removes_browser_chrome(self):
        raw = "\n".join([
            "9 / 27 / 24 , 5 : 08 PM",
            "维 基 百 科 自 由 的 百 科 全 书",
            "壶 口 瀑 布 是 黄 河 中 游 的 天 然 瀑 布 。",
            "https://zh.wikipedia.org/wiki/壶口瀑布",
            "检索自 \"https://zh.wikipedia.org/w/index.php?title=壶口瀑布\"",
        ])
        cleaned = clean_ocr_text(raw)
        self.assertNotIn("9 / 27 / 24", cleaned)
        self.assertNotIn("维基百科", cleaned)
        self.assertNotIn("http", cleaned)
        self.assertIn("壶口瀑布是黄河中游的天然瀑布。", cleaned)

    def test_clean_ocr_text_strips_inline_timestamp(self):
        raw = "黄河壶口瀑布位于山西省。9 / 27 / 24 , 5 : 08 PM自由的百科全书"
        cleaned = clean_ocr_text(raw)
        self.assertNotIn("9 / 27 / 24", cleaned)
        self.assertNotIn("自由的百科全书", cleaned)
        self.assertIn("黄河壶口瀑布位于山西省。", cleaned)

    def test_clean_ocr_text_drops_retrieved_from_lines(self):
        raw = 'Retrieved from "https://en.wikipedia.org/w/index.php?title=Hukou"'
        self.assertEqual(clean_ocr_text(raw), "")

    def test_clean_ocr_text_keeps_normal_lines(self):
        self.assertEqual(clean_ocr_text("山西省临汾市吉县"), "山西省临汾市吉县")


class NormalizeQueryTest(unittest.TestCase):
    def test_strips_trailing_punctuation_and_fullwidth_spaces(self):
        self.assertEqual(normalize_query("　降龙十八掌有哪些招式？　"), "降龙十八掌有哪些招式")

    def test_fullwidth_latin_and_digits(self):
        self.assertEqual(normalize_query("ＡＢＣ１２３？"), "ABC123")

    def test_collapses_inner_spaces(self):
        self.assertEqual(normalize_query("韦小宝   七个老婆"), "韦小宝 七个老婆")

    def test_empty(self):
        self.assertEqual(normalize_query("   "), "")


if __name__ == "__main__":
    unittest.main()
