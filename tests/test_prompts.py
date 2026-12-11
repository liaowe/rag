"""Chinese-specific prompt rules: they must exist in every retrieval/answer prompt."""

import unittest

from bilingual_rag import prompts


class ChineseRulesTest(unittest.TestCase):
    def test_answer_prompts_carry_chinese_rules(self):
        for text in (prompts.SYSTEM_PROMPT, prompts.DEEP_SYSTEM_PROMPT,
                     prompts.KNOWLEDGE_SYSTEM_PROMPT):
            self.assertIn("中文作答规则", text)
            self.assertIn("简体中文", text)

    def test_retrieval_prompts_carry_chinese_rules(self):
        for text in (prompts.EXPANSION_PROMPT, prompts.RERANK_PROMPT,
                     prompts.ENTITY_FILTER_PROMPT):
            self.assertIn("中文", text)
        self.assertIn("中文检索规则", prompts.EXPANSION_PROMPT)
        self.assertIn("中文检索规则", prompts.RERANK_PROMPT)

    def test_enumeration_prompts_mention_chinese_quotes(self):
        self.assertIn("中文", prompts.ENUM_EXTRACT_PROMPT)
        self.assertIn("十八", prompts.ENUM_SYSTEM_PROMPT)
        self.assertIn("中文", prompts.ENUM_CANONICAL_PROMPT)

    def test_prompts_still_have_placeholders(self):
        self.assertIn("{context}", prompts.SYSTEM_PROMPT)
        self.assertIn("{question}", prompts.HUMAN_PROMPT)


if __name__ == "__main__":
    unittest.main()
