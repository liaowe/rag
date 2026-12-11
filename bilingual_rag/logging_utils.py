"""
Logging setup shared by the CLI and the API server.

8、服务与运维：日志格式、UTF-8 输出、ANSI 颜色开关
"""

from __future__ import annotations

import logging
import os
import sys

from bilingual_rag.console import configure_stdout, resolve_colors

_CONFIGURED = False


def setup_logging(
    level: str | int = "INFO",
    *,
    colors: bool | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure console logging once; returns the package logger.

    Colour is opt-in (``BRAG_LOG_COLORS=1``) because legacy Windows consoles
    render ANSI escapes as literal ``[32m`` noise.
    """
    global _CONFIGURED
    logger = logging.getLogger("bilingual_rag")
    if _CONFIGURED and not force:
        return logger

    configure_stdout()

    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    env_level = os.environ.get("BRAG_LOG_LEVEL")
    if env_level and not force:
        level = getattr(logging, env_level.upper(), level)

    logger.setLevel(level)
    logger.handlers.clear()

    use_colors = resolve_colors(colors)
    handler: logging.Handler
    if use_colors:
        try:
            from rich.logging import RichHandler

            handler = RichHandler(rich_tracebacks=True, show_path=False, markup=False)
            fmt = "%(message)s"
        except Exception:  # pragma: no cover - rich optional at runtime
            handler = logging.StreamHandler(stream=sys.stderr)
            fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    else:
        handler = logging.StreamHandler(stream=sys.stderr)
        fmt = "%(asctime)s | %(levelname)-7s | %(message)s"

    handler.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))
    logger.addHandler(handler)
    logger.propagate = False

    # Third-party libraries are noisy at INFO level.
    for noisy in ("httpx", "urllib3", "chromadb", "openai", "jieba",
                  "sentence_transformers", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    base = "bilingual_rag"
    return logging.getLogger(f"{base}.{name}" if name else base)
