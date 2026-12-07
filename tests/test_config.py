"""Tests for the YAML configuration layer (rag_config.yaml + env precedence)."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bilingual_rag import config as config_module
from bilingual_rag.config import ConfigError, Settings, load_config_file

CONFIG_TEXT = """
paths:
  input_dir: corpus
  data_dir: runtime
  chroma_dir: runtime/vectors
chunking:
  chunk_size: 480
  chunk_overlap: 60
  add_context_header: false
  suffixes: [.pdf, .md]
embedding:
  provider: hash
  model: test-embedding
  dim: 256
retrieval:
  top_k: 4
  candidate_k: 22
  fusion: weighted
  alpha: 0.7
ocr:
  mode: off
  dpi: 150
llm:
  provider: api
  model: test-model
  api_key: ${TEST_LLM_KEY}
logging:
  level: WARNING
"""


class YamlConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = self.root / "rag_config.yaml"
        self.config.write_text(CONFIG_TEXT, encoding="utf-8")

        # isolate from the developer's .env and real environment
        clean_env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("BRAG_", "OPENAI_", "DASHSCOPE_", "SILICONFLOW_", "DEEPSEEK_"))
        }
        clean_env["TEST_LLM_KEY"] = "sk-from-env"
        self.env_patch = mock.patch.dict(os.environ, clean_env, clear=True)
        self.env_patch.start()
        self.dotenv_patch = mock.patch.object(config_module, "_DOTENV_LOADED", True)
        self.dotenv_patch.start()

    def tearDown(self):
        self.dotenv_patch.stop()
        self.env_patch.stop()
        self.tmp.cleanup()

    def build(self, **overrides):
        return Settings.from_env(config=self.config, **overrides)

    # ------------------------------------------------------------------ basic
    def test_values_are_loaded_from_yaml(self):
        settings = self.build()
        self.assertEqual(settings.chunk_size, 480)
        self.assertEqual(settings.chunk_overlap, 60)
        self.assertFalse(settings.add_context_header)
        self.assertEqual(settings.embedding_space, "hash:256")
        self.assertEqual(settings.top_k, 4)
        self.assertEqual(settings.fusion, "weighted")
        self.assertEqual(settings.llm_model, "test-model")
        self.assertEqual(settings.log_level, "WARNING")
        self.assertEqual(settings.config_file, self.config.resolve())
        self.assertEqual(settings.config_warnings_list, [])

    def test_relative_paths_resolve_against_config_file(self):
        settings = self.build()
        base = self.root.resolve()
        self.assertEqual(settings.input_dir, base / "corpus")
        self.assertEqual(settings.data_dir, base / "runtime")
        self.assertEqual(settings.chroma_dir, base / "runtime" / "vectors")
        # derived default: <data_dir>/ocr_cache
        self.assertEqual(settings.ocr_cache_dir, base / "runtime" / "ocr_cache")
        for path in (settings.data_dir, settings.chroma_dir, settings.ocr_cache_dir):
            self.assertTrue(path.exists(), f"{path} should be created")

    def test_list_coerced_to_tuple(self):
        self.assertEqual(self.build().supported_suffixes, (".pdf", ".md"))

    def test_string_booleans_and_ints_are_coerced(self):
        text = CONFIG_TEXT.replace("add_context_header: false", 'add_context_header: "false"')
        text = text.replace("chunk_size: 480", 'chunk_size: "480"')
        self.config.write_text(text, encoding="utf-8")
        settings = self.build()
        self.assertFalse(settings.add_context_header)
        self.assertEqual(settings.chunk_size, 480)

    # ------------------------------------------------------------- expansion
    def test_env_placeholder_expansion(self):
        self.assertEqual(self.build().llm_api_key, "sk-from-env")

    def test_env_placeholder_default(self):
        self.config.write_text(
            "llm:\n  provider: api\n  api_key: ${MISSING_KEY:-fallback}\n",
            encoding="utf-8",
        )
        self.assertEqual(self.build().llm_api_key, "fallback")

    # ------------------------------------------------------------- precedence
    def test_environment_overrides_yaml(self):
        os.environ["BRAG_TOP_K"] = "9"
        os.environ["BRAG_CHUNK_SIZE"] = "320"
        settings = self.build()
        self.assertEqual(settings.top_k, 9)
        self.assertEqual(settings.chunk_size, 320)
        self.assertIn("top_k", settings.config_sources["env"])

    def test_explicit_arguments_win_over_environment_and_yaml(self):
        os.environ["BRAG_TOP_K"] = "9"
        settings = self.build(top_k=2, chunk_size=200)
        self.assertEqual(settings.top_k, 2)
        self.assertEqual(settings.chunk_size, 200)

    def test_provider_autodetect_when_not_configured(self):
        self.config.write_text(
            "embedding:\n  model: m\nllm:\n  model: m2\n", encoding="utf-8"
        )
        os.environ["OPENAI_API_KEY"] = "sk-test"
        settings = self.build()
        self.assertEqual(settings.embed_provider, "api")
        self.assertEqual(settings.llm_provider, "api")

    # ----------------------------------------------------------------- errors
    def test_unknown_keys_produce_warnings(self):
        self.config.write_text(
            "chunking:\n  chunk_size: 400\n  chunk_sizes: 900\nbogus:\n  x: 1\n",
            encoding="utf-8",
        )
        settings = self.build()
        warnings = " ".join(settings.config_warnings_list)
        self.assertIn("chunk_sizes", warnings)
        self.assertIn("bogus", warnings)
        self.assertEqual(settings.chunk_size, 400)

    def test_invalid_yaml_raises(self):
        self.config.write_text("chunking: [unclosed\n", encoding="utf-8")
        with self.assertRaises(ConfigError):
            self.build()

    def test_missing_config_file_warns(self):
        missing = self.root / "nope.yaml"
        settings = Settings.from_env(config=missing)
        self.assertTrue(any("not found" in w for w in settings.config_warnings_list))
        self.assertIsNone(settings.config_file)

    def test_load_config_file_none(self):
        warnings = []
        self.assertEqual(load_config_file(None, warnings), {})
        self.assertEqual(warnings, [])

    def test_replace_keeps_config_path(self):
        settings = self.build()
        copy = settings.replace(top_k=1)
        self.assertEqual(copy.top_k, 1)
        self.assertEqual(copy.config_file, settings.config_file)


class ShippedConfigTest(unittest.TestCase):
    """The rag_config.yaml shipped with the project must stay valid."""

    def test_project_config_loads_without_warnings(self):
        config_path = config_module.PROJECT_ROOT / config_module.APP_CONFIG_NAME
        self.assertTrue(config_path.exists(), "rag_config.yaml is missing")
        warnings = []
        values = load_config_file(config_path, warnings)
        self.assertEqual(warnings, [], f"unexpected warnings: {warnings}")
        self.assertIn("chunk_size", values)
        self.assertIn("top_k", values)
        self.assertIn("collection", values)
        self.assertIn("vector_backend", values)
        self.assertIn("embed_provider", values)
        self.assertIn("ocr_mode", values)
        self.assertIn("supported_suffixes", values)


class EngineUsesConfigTest(unittest.TestCase):
    """The engine must really consume values from rag_config.yaml."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "input").mkdir()
        (self.root / "input" / "a.txt").write_text(
            "健康档案：张三九，男，血型为O型，居住在上海市。血压135/85毫米汞柱。",
            encoding="utf-8",
        )
        self.config = self.root / "conf.yaml"
        self.config.write_text(
            "\n".join([
                "paths:",
                "  input_dir: input",
                "  data_dir: data",
                "collection:",
                "  name: cfg_demo",
                "  backend: local",
                "chunking:",
                "  chunk_size: 200",
                "  chunk_overlap: 20",
                "embedding:",
                "  provider: hash",
                "  dim: 128",
                "retrieval:",
                "  top_k: 2",
                "ocr:",
                "  mode: off",
                "llm:",
                "  provider: none",
            ]),
            encoding="utf-8",
        )
        clean_env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("BRAG_", "OPENAI_", "DASHSCOPE_", "SILICONFLOW_", "DEEPSEEK_"))
        }
        self.env_patch = mock.patch.dict(os.environ, clean_env, clear=True)
        self.env_patch.start()
        self.dotenv_patch = mock.patch.object(config_module, "_DOTENV_LOADED", True)
        self.dotenv_patch.start()

    def tearDown(self):
        self.dotenv_patch.stop()
        self.env_patch.stop()
        self.tmp.cleanup()

    def test_index_uses_yaml_collection_and_chunking(self):
        from bilingual_rag.engine import RagEngine

        settings = Settings.from_env(config=self.config)
        engine = RagEngine(settings)
        report = engine.index(rebuild=True)

        self.assertEqual(engine.settings.collection, "cfg_demo")
        self.assertEqual(engine.store.collection_name, "cfg_demo")
        self.assertEqual(engine.settings.chunk_size, 200)
        self.assertEqual(settings.data_dir, self.root.resolve() / "data")
        self.assertGreater(report.chunks_added, 0)
        hits = engine.search("血型", k=2)
        self.assertTrue(hits)
        self.assertTrue(any("O型" in hit.text for hit in hits))


if __name__ == "__main__":
    unittest.main()
