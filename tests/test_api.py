"""API tests: health, search, ask, streaming, indexing (local backend, no network)."""

import json
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from bilingual_rag.api import create_app
from bilingual_rag.config import Settings

ZH = (
    "健康档案：张三九，男，血型为O型，居住在上海市。医生建议每周至少运动三次，"
    "每次30分钟。空腹血糖为6.8毫摩尔/升，血压为135/85毫米汞柱。"
)
EN = (
    "Llama 2 is a collection of pretrained models with 7B, 13B and 70B parameters. "
    "The pretraining corpus was increased by 40% and grouped-query attention was adopted."
)


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "input").mkdir()
        (root / "input" / "健康档案.txt").write_text(ZH, encoding="utf-8")
        (root / "input" / "llama2.txt").write_text(EN, encoding="utf-8")

        settings = Settings(
            input_dir=root / "input",
            data_dir=root / "data",
            chroma_dir=root / "data" / "chroma",
            vector_backend="local",
            embed_provider="hash",
            embed_dim=128,
            collection="api_test",
            chunk_size=100,
            chunk_overlap=10,
            llm_provider="none",
        )
        settings.ensure_dirs()
        cls.client = TestClient(create_app(settings))
        cls.client.__enter__()
        response = cls.client.post("/api/index", json={"rebuild": True, "wait": True})
        assert response.status_code == 200, response.text

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.tmp.cleanup()

    def test_health(self):
        payload = self.client.get("/api/health").json()
        self.assertEqual(payload["status"], "ok")
        self.assertGreater(payload["chunks"], 0)

    def test_stats(self):
        payload = self.client.get("/api/stats").json()
        self.assertEqual(payload["documents"], 2)
        self.assertIn("zh", payload["by_language"])

    def test_search(self):
        payload = self.client.post("/api/search", json={"query": "血型", "k": 2}).json()
        self.assertGreaterEqual(payload["count"], 1)
        self.assertTrue(any("O型" in hit["text"] for hit in payload["hits"]))

    def test_search_filters_by_multiple_sources(self):
        payload = self.client.post("/api/search", json={
            "query": "the model", "k": 10, "sources": ["llama2.txt"],
        }).json()
        self.assertGreaterEqual(payload["count"], 1)
        self.assertTrue(all(hit["source"] == "llama2.txt" for hit in payload["hits"]))

    def test_search_accepts_two_sources(self):
        payload = self.client.post("/api/search", json={
            "query": "血型 模型", "k": 10,
            "sources": ["健康档案.txt", "llama2.txt"],
        }).json()
        sources = {hit["source"] for hit in payload["hits"]}
        self.assertTrue(sources)
        self.assertTrue(sources <= {"健康档案.txt", "llama2.txt"})

    def test_ask(self):
        payload = self.client.post("/api/ask", json={"question": "张三九的血型是什么？", "k": 2}).json()
        self.assertIn("O型", payload["answer"])
        self.assertTrue(payload["citations"])
        self.assertIn("timings_ms", payload)

    def test_ask_english(self):
        payload = self.client.post("/api/ask", json={"question": "How large is the Llama 2 corpus increase?"}).json()
        self.assertIn("40%", payload["answer"])

    def test_ask_validation(self):
        response = self.client.post("/api/ask", json={"question": ""})
        self.assertEqual(response.status_code, 422)

    def test_stream(self):
        with self.client.stream(
            "POST", "/api/ask/stream", json={"question": "血型是什么？", "k": 2}
        ) as response:
            self.assertEqual(response.status_code, 200)
            body = "".join(response.iter_text())
        self.assertIn("data: [DONE]", body)
        events = [
            json.loads(line[6:])
            for line in body.splitlines()
            if line.startswith("data: {")
        ]
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[0], "citations")
        self.assertIn("done", kinds)

    def test_ui_is_served(self):
        response = self.client.get("/ui")
        self.assertEqual(response.status_code, 200)
        self.assertIn("html", response.headers["content-type"].lower())

    def test_index_plan(self):
        payload = self.client.get("/api/index/plan").json()
        self.assertEqual(payload["total"], 2)
        self.assertEqual(payload["to_index"], 0, "everything is already indexed")
        self.assertEqual(payload["unchanged"], 2)

    def test_background_index_job(self):
        # no changes -> the job should finish quickly with 0 indexed files
        start = self.client.post("/api/index", json={"rebuild": False})
        self.assertEqual(start.status_code, 200)
        self.assertIn(start.json()["state"], {"running", "done"})
        deadline = time.time() + 60
        snapshot = {}
        while time.time() < deadline:
            snapshot = self.client.get("/api/index/status").json()
            if snapshot["state"] in ("done", "error"):
                break
            time.sleep(0.2)
        self.assertEqual(snapshot["state"], "done", snapshot)
        self.assertEqual(snapshot["report"]["files_indexed"], 0)
        self.assertTrue(snapshot["finished_at"])

    def test_index_rebuild_rejected_while_running(self):
        # start a rebuild, then a second start must be rejected with 409
        first = self.client.post("/api/index", json={"rebuild": True})
        second = self.client.post("/api/index", json={"rebuild": True})
        if first.json()["state"] == "running":
            self.assertEqual(second.status_code, 409)
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.client.get("/api/index/status").json()["state"] != "running":
                break
            time.sleep(0.2)


class AuthTest(unittest.TestCase):
    TOKEN = "s3cret-token"
    HEADERS = {"X-API-Token": "s3cret-token"}

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "input").mkdir()
        (root / "input" / "健康档案.txt").write_text(ZH, encoding="utf-8")
        settings = Settings(
            input_dir=root / "input",
            data_dir=root / "data",
            chroma_dir=root / "data" / "chroma",
            vector_backend="local",
            embed_provider="hash",
            embed_dim=128,
            collection="api_auth_test",
            chunk_size=100,
            chunk_overlap=10,
            llm_provider="none",
            api_auth="on",
            api_auth_token=cls.TOKEN,
        )
        settings.ensure_dirs()
        cls.client = TestClient(create_app(settings))
        cls.client.__enter__()
        response = cls.client.post(
            "/api/index", json={"rebuild": True, "wait": True}, headers=cls.HEADERS
        )
        assert response.status_code == 200, response.text

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.tmp.cleanup()

    def test_api_requires_token(self):
        self.assertEqual(self.client.get("/api/health").status_code, 401)
        self.assertEqual(self.client.post("/api/search", json={"query": "血型"}).status_code, 401)

    def test_wrong_token_is_rejected(self):
        response = self.client.get("/api/health", headers={"X-API-Token": "nope"})
        self.assertEqual(response.status_code, 401)
        self.assertIn("token", response.json()["detail"])

    def test_token_header_is_accepted(self):
        response = self.client.get("/api/health", headers=self.HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_bearer_token_is_accepted(self):
        response = self.client.get(
            "/api/health", headers={"Authorization": f"Bearer {self.TOKEN}"}
        )
        self.assertEqual(response.status_code, 200)

    def test_ui_stays_public(self):
        response = self.client.get("/ui")
        self.assertNotEqual(response.status_code, 401)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            Settings(api_auth="on", api_auth_token="")
        self.assertTrue(Settings(api_auth="auto", api_auth_token="x").auth_enabled)
        self.assertFalse(Settings(api_auth="off", api_auth_token="x").auth_enabled)


if __name__ == "__main__":
    unittest.main()
