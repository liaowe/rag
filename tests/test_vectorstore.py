"""Vector-store factory: cached chromadb probe verdicts."""

import json
import tempfile
import unittest
from pathlib import Path

from bilingual_rag.vectorstore import _probe_signature, probe_chroma


class ProbeCacheTest(unittest.TestCase):
    def _write_cache(self, directory: Path, ok: bool, detail: str) -> None:
        (directory / "chroma_probe.json").write_text(
            json.dumps({"signature": _probe_signature(), "ok": ok, "detail": detail}),
            encoding="utf-8",
        )

    def test_cached_crash_is_reported_without_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_cache(root, False, "crashed (cached test)")
            ok, detail, cached = probe_chroma(root, timeout=1)
            self.assertFalse(ok)
            self.assertTrue(cached)
            self.assertIn("crashed", detail)

    def test_cached_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_cache(root, True, "ok")
            ok, detail, cached = probe_chroma(root, timeout=1)
            self.assertTrue(ok)
            self.assertTrue(cached)
            self.assertEqual(detail, "ok")

    def test_stale_cache_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "chroma_probe.json").write_text(
                json.dumps({"signature": "old-signature", "ok": True, "detail": "ok"}),
                encoding="utf-8",
            )
            # no matching cache -> it will run the real probe; only assert it is not
            # treated as a cache hit (this environment crashes, so cached must be False)
            _ok, _detail, cached = probe_chroma(root, timeout=60)
            self.assertFalse(cached)


if __name__ == "__main__":
    unittest.main()
