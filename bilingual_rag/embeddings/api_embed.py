"""OpenAI-compatible embedding endpoint wrapper.

Works with OpenAI, DashScope (阿里云百炼), SiliconFlow, DeepSeek-compatible
gateways, vLLM, LM Studio, Ollama (``/v1`` mode) and any service exposing
``POST /v1/embeddings``.
"""

from __future__ import annotations

from typing import List, Sequence

from langchain_core.embeddings import Embeddings

from bilingual_rag.logging_utils import get_logger

logger = get_logger("embeddings.api")


class OpenAICompatEmbeddings(Embeddings):
    """Thin adapter over ``langchain_openai.OpenAIEmbeddings``."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 64,
        dimensions: int | None = None,
    ) -> None:
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "langchain-openai is required for BRAG_EMBED_PROVIDER=api.\n"
                "  pip install -r requirements.txt"
            ) from exc

        self.model = model
        self.batch_size = max(1, batch_size)
        kwargs = {
            "model": model,
            "chunk_size": self.batch_size,
            # Required for non-OpenAI gateways: avoid tiktoken-side truncation.
            "check_embedding_ctx_length": False,
            "max_retries": 3,
        }
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url.rstrip("/")
        if dimensions:
            kwargs["dimensions"] = dimensions
        try:
            self._client = OpenAIEmbeddings(**kwargs)
        except TypeError:  # older langchain-openai field names
            legacy = dict(kwargs)
            if "api_key" in legacy:
                legacy["openai_api_key"] = legacy.pop("api_key")
            if "base_url" in legacy:
                legacy["openai_api_base"] = legacy.pop("base_url")
            self._client = OpenAIEmbeddings(**legacy)
        logger.info("using embedding endpoint %s (%s)", base_url or "default", model)

    # ------------------------------------------------------------ interface
    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._client.embed_documents(list(texts))
        return [list(map(float, vec)) for vec in vectors]

    def embed_query(self, text: str) -> List[float]:
        return list(map(float, self._client.embed_query(text)))

    def __repr__(self) -> str:  # pragma: no cover
        return f"OpenAICompatEmbeddings(model={self.model!r})"
