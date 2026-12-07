"""Local sentence-transformers embeddings (optional extra).

Install with::

    pip install -r requirements-local.txt

Recommended bilingual models:

* ``BAAI/bge-m3``             – multilingual, best quality, ~2 GB, supports 8k context
* ``BAAI/bge-small-zh-v1.5``  – Chinese-first, tiny (95 MB), very fast on CPU
* ``intfloat/multilingual-e5-small`` – balanced Chinese/English, ~470 MB

Note: the model card of BGE recommends prefixing queries with
``"为这个句子生成表示以用于检索相关文章："``; this is handled by
``query_instruction`` below when the model name starts with ``BAAI/bge``.
"""

from __future__ import annotations

from typing import List, Sequence

from langchain_core.embeddings import Embeddings

from bilingual_rag.logging_utils import get_logger

logger = get_logger("embeddings.local")

_BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
_E5_QUERY_PREFIX = "query: "


class LocalSTEmbeddings(Embeddings):
    """Sentence-transformers embedder running fully offline."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str = "cpu",
        normalize: bool = True,
        batch_size: int = 32,
    ) -> None:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            from sentence_transformers import SentenceTransformer  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Local embeddings need the optional dependencies:\n"
                "  pip install -r requirements-local.txt\n"
                "or use BRAG_EMBED_PROVIDER=hash (offline) / api (remote)."
            ) from exc

        self.model_name = model_name
        self._query_prefix = ""
        lowered = model_name.lower()
        if "bge-" in lowered and "zh" in lowered:
            self._query_prefix = _BGE_QUERY_INSTRUCTION
        elif "e5" in lowered:
            self._query_prefix = _E5_QUERY_PREFIX

        logger.info("loading local embedding model %s on %s", model_name, device)
        self._client = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": normalize, "batch_size": batch_size},
        )

    # ------------------------------------------------------------ interface
    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        return self._client.embed_documents(list(texts))

    def embed_query(self, text: str) -> List[float]:
        return self._client.embed_query(self._query_prefix + text)

    def __repr__(self) -> str:  # pragma: no cover
        return f"LocalSTEmbeddings(model={self.model_name!r})"
