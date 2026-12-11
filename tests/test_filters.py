"""Where-clause helpers and enumeration detection (file-filter safety net)."""

import unittest

from bilingual_rag.enumerate import is_enumeration_question
from bilingual_rag.filters import matches_where, sources_in_where


class SourcesInWhereTest(unittest.TestCase):
    def test_none_means_all_files(self):
        self.assertIsNone(sources_in_where(None))
        self.assertIsNone(sources_in_where({}))

    def test_single_source(self):
        self.assertEqual(sources_in_where({"source": "a.pdf"}), {"a.pdf"})

    def test_in_list(self):
        where = {"source": {"$in": ["a.pdf", "b.pdf"]}}
        self.assertEqual(sources_in_where(where), {"a.pdf", "b.pdf"})

    def test_lang_only_does_not_constrain_source(self):
        self.assertIsNone(sources_in_where({"lang": "zh"}))

    def test_and_clause(self):
        where = {"$and": [{"lang": "zh"}, {"source": {"$in": ["a.pdf"]}}]}
        self.assertEqual(sources_in_where(where), {"a.pdf"})

    def test_or_clause_unions(self):
        where = {"$or": [{"source": "a.pdf"}, {"source": "b.pdf"}]}
        self.assertEqual(sources_in_where(where), {"a.pdf", "b.pdf"})

    def test_matches_where_in(self):
        self.assertTrue(matches_where({"source": "a.pdf"}, {"source": {"$in": ["a.pdf"]}}))
        self.assertFalse(matches_where({"source": "c.pdf"}, {"source": {"$in": ["a.pdf"]}}))


class EnumerationDetectionTest(unittest.TestCase):
    def test_relational_list_question_is_not_enumeration(self):
        self.assertFalse(is_enumeration_question("阿飞的朋友有哪些"))
        self.assertFalse(is_enumeration_question("杨过认识哪些女孩子"))

    def test_move_enumeration_still_detected(self):
        self.assertTrue(is_enumeration_question("降龙十八掌有哪些招式？"))
        self.assertTrue(is_enumeration_question("列出全部成员"))
        self.assertTrue(is_enumeration_question("古龙作品名单"))


if __name__ == "__main__":
    unittest.main()
