"""Offline integration test for the OpenAI-compatible providers.

Starts a tiny mock server that implements ``/v1/embeddings`` and
``/v1/chat/completions`` (including streaming), then drives the real engine
against it.  This verifies the ``api`` embedding + LLM code paths without any
API key or internet access.
"""

import json
import math
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from bilingual_rag.config import Settings
from bilingual_rag.engine import RagEngine

EMBED_DIM = 32


def fake_vector(text: str):
    """Deterministic bag-of-characters vector (enough for a retrieval smoke test)."""
    vector = [0.0] * EMBED_DIM
    for index, char in enumerate(text):
        vector[(ord(char) + index) % EMBED_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


mock = FastAPI()


@mock.post("/v1/embeddings")
async def embeddings(request: Request):
    payload = await request.json()
    inputs = payload.get("input") or []
    if isinstance(inputs, str):
        inputs = [inputs]
    return {
        "object": "list",
        "model": payload.get("model", "mock-embedding"),
        "data": [
            {"object": "embedding", "index": index, "embedding": fake_vector(text)}
            for index, text in enumerate(inputs)
        ],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }


@mock.post("/v1/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()
    streaming = bool(payload.get("stream"))
    answer = "这是模拟模型回答：血型为 O 型 [1]。"
    if streaming:
        def events():
            for token in ["这是", "模拟", "模型", "回答", "：", "O 型", " [1]", "。"]:
                chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": payload.get("model", "mock-chat"),
                    "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            final = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": payload.get("model", "mock-chat"),
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return JSONResponse({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model", "mock-chat"),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 42, "completion_tokens": 12, "total_tokens": 54},
    })


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ProviderIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import uvicorn

        cls.port = _free_port()
        cls.server = uvicorn.Server(
            uvicorn.Config(mock, host="127.0.0.1", port=cls.port, log_level="error")
        )
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        cls._wait_ready()

        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "input").mkdir()
        (root / "input" / "健康档案.txt").write_text(
            "张三九，男，血型为O型，居住在上海市。血压为135/85毫米汞柱。",
            encoding="utf-8",
        )
        cls.settings = Settings(
            input_dir=root / "input",
            data_dir=root / "data",
            chroma_dir=root / "data" / "chroma",
            vector_backend="local",
            collection="provider_test",
            embed_provider="api",
            embed_model="mock-embedding",
            embed_base_url=f"http://127.0.0.1:{cls.port}/v1",
            embed_api_key="test-key",
            embed_batch_size=8,
            llm_provider="api",
            llm_model="mock-chat",
            llm_base_url=f"http://127.0.0.1:{cls.port}/v1",
            llm_api_key="test-key",
            chunk_size=80,
            chunk_overlap=10,
            top_k=2,
        )
        cls.settings.ensure_dirs()
        cls.engine = RagEngine(cls.settings)
        cls.report = cls.engine.index(rebuild=True)

    @classmethod
    def _wait_ready(cls, timeout: float = 20.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", cls.port), timeout=0.5):
                    return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("mock server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def test_embedding_api_indexed_documents(self):
        self.assertEqual(self.report.files_indexed, 1)
        self.assertGreater(self.report.total_chunks, 0)
        self.assertEqual(self.engine.store.meta.dim, EMBED_DIM)

    def test_llm_answer_and_citations(self):
        answer = self.engine.ask("张三九的血型是什么？", k=2)
        self.assertEqual(answer.mode, "llm")
        self.assertIn("模拟模型回答", answer.text)
        self.assertTrue(answer.citations)
        self.assertEqual(answer.citations[0].index, 1)
        self.assertIn("total_tokens", answer.usage)

    def test_llm_streaming(self):
        events = list(self.engine.stream_answer("张三九的血型是什么？", k=2))
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[0], "citations")
        self.assertEqual(kinds[-1], "done")
        text = "".join(e.get("text", "") for e in events if e["type"] == "token")
        self.assertIn("模拟模型回答", text)
        self.assertEqual(events[-1]["mode"], "llm")

    def test_condense_question_with_history(self):
        history = [
            {"role": "user", "content": "张三九是谁？"},
            {"role": "assistant", "content": "是一名患者。"},
        ]
        answer = self.engine.ask("他的血型呢？", k=2, history=history)
        self.assertIsNotNone(answer.rewritten_question)
        self.assertEqual(answer.mode, "llm")


if __name__ == "__main__":
    unittest.main()
