"""Embedding providers.

Three back ends are available, selected with ``BRAG_EMBED_PROVIDER``:

``hash``
    Zero-dependency, fully offline feature-hashing embedder (character n-grams for
    Chinese, word unigrams/bigrams for English).  Good enough to run the whole
    pipeline out of the box, but it is *lexical*, not semantic.
``api``
    Any OpenAI-compatible ``/v1/embeddings`` endpoint: OpenAI, DashScope
    (``text-embedding-v3``), SiliconFlow (``BAAI/bge-m3``), vLLM, Ollama, ...
``local``
    ``sentence-transformers`` (e.g. ``BAAI/bge-small-zh-v1.5`` or
    ``BAAI/bge-m3``) running on your own machine; requires
    ``pip install -r requirements-local.txt``.
    
    
    向量模型：`hash`（离线）/ OpenAI 兼容 API / 本地模型local
"""

from __future__ import annotations

from typing import Any, Dict

from langchain_core.embeddings import Embeddings

from bilingual_rag.embeddings.api_embed import OpenAICompatEmbeddings
from bilingual_rag.embeddings.hash_embed import HashEmbeddings
from bilingual_rag.embeddings.local_embed import LocalSTEmbeddings
from bilingual_rag.logging_utils import get_logger

logger = get_logger("embeddings")

_CACHE: Dict[str, Embeddings] = {}


def build_embeddings(settings: Any) -> Embeddings:
    """Create the embedding model described by ``settings`` (cached per config)."""
    key = "|".join([
        settings.embed_provider,
        settings.embed_model,
        str(settings.embed_dim),
        str(settings.embed_base_url),
        str(settings.embed_device),
        str(settings.embed_batch_size),
    ])
    if key in _CACHE:
        return _CACHE[key]

    provider = settings.embed_provider
    if provider == "hash":
        model: Embeddings = HashEmbeddings(dim=settings.embed_dim, normalize=settings.embed_normalize)
    elif provider == "api":
        if not settings.embed_api_key:
            raise ValueError(
                "BRAG_EMBED_PROVIDER=api requires an API key "
                "(set BRAG_EMBED_API_KEY or OPENAI_API_KEY in .env)"
            )
        model = OpenAICompatEmbeddings(
            model=settings.embed_model,
            api_key=settings.embed_api_key,
            base_url=settings.embed_base_url,
            batch_size=settings.embed_batch_size,
        )
    elif provider == "local":
        model = LocalSTEmbeddings(
            model_name=settings.embed_model,
            device=settings.embed_device,
            normalize=settings.embed_normalize,
            batch_size=settings.embed_batch_size,
        )
    else:  # pragma: no cover - validated in Settings
        raise ValueError(f"unknown embedding provider: {provider}")

    logger.info("embedding provider=%s model=%s", provider, settings.embed_model)
    _CACHE[key] = model
    return model


def clear_embedding_cache() -> None:
    _CACHE.clear()


__all__ = [
    "Embeddings",
    "HashEmbeddings",
    "OpenAICompatEmbeddings",
    "LocalSTEmbeddings",
    "build_embeddings",
    "clear_embedding_cache",
]
