"""LLM back ends.

``none``  – no model configured: the engine answers extractively from the
            retrieved passages (still fully functional, zero cost, zero setup).
``api``   – any OpenAI-compatible ``/v1/chat/completions`` endpoint, e.g.
            DeepSeek, DashScope (qwen-*), Moonshot, OpenAI, vLLM, Ollama.
            
7、生成回答：构建 `ChatOpenAI`、思考模式开关、模型探测
"""

from __future__ import annotations

from typing import Any

from bilingual_rag.logging_utils import get_logger

logger = get_logger("llm")


def build_chat_model(settings: Any):
    """Return a LangChain chat model, or ``None`` for extractive mode."""
    if settings.llm_provider == "none":
        return None
    if not settings.llm_api_key:
        logger.warning("BRAG_LLM_PROVIDER=api but no API key found; falling back to extractive answers")
        return None

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "langchain-openai is required for BRAG_LLM_PROVIDER=api.\n"
            "  pip install -r requirements.txt"
        ) from exc

    kwargs: dict = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "timeout": settings.llm_timeout,
        "max_retries": 2,
        "api_key": settings.llm_api_key,
    }
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url.rstrip("/")

    # DeepSeek reasoning ("thinking") is enabled by default and can take minutes on
    # RAG answers.  "auto" turns it off for fast interactive answers; set
    # llm.thinking=on when you want the deeper (slower) reasoning mode.
    thinking = (getattr(settings, "thinking", "auto") or "auto").lower()
    if thinking != "auto" and "deepseek" in (settings.llm_model or "").lower():
        kwargs["extra_body"] = {
            "thinking": {"type": "enabled" if thinking == "on" else "disabled"}
        }
    elif thinking == "auto" and "deepseek" in (settings.llm_model or "").lower():
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    try:
        model = ChatOpenAI(**kwargs)
    except TypeError:  # older field names
        legacy = dict(kwargs)
        legacy["openai_api_key"] = legacy.pop("api_key")
        if "base_url" in legacy:
            legacy["openai_api_base"] = legacy.pop("base_url")
        model = ChatOpenAI(**legacy)
    logger.info("using chat model %s via %s", settings.llm_model, settings.llm_base_url or "default")
    return model


def describe_llm(settings: Any) -> str:
    if settings.llm_provider == "none" or not settings.llm_api_key:
        return "extractive (no LLM)"
    return f"{settings.llm_model} @ {settings.llm_base_url or 'api.openai.com'}"
