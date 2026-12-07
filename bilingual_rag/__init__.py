"""bilingual_rag — a Chinese/English RAG toolkit built on LangChain 1.2 + Chroma.

Main entry points:
    from bilingual_rag import RagEngine, Settings

    settings = Settings.from_env()
    engine = RagEngine(settings)
    engine.index()                      # index everything under input/
    answer = engine.ask("什么是健康档案？")  # -> Answer(text, citations, contexts)
"""

from bilingual_rag.config import Settings

try:  # pragma: no cover - the happy path is exercised by every other test
    from bilingual_rag.engine import Answer, Citation, RagEngine, SearchHit
except ModuleNotFoundError as exc:  # dependency missing: give an actionable hint
    import sys

    venv_python = (
        r".venv\Scripts\python.exe" if sys.platform == "win32" else ".venv/bin/python"
    )
    raise ModuleNotFoundError(
        f"缺少依赖 `{exc.name}`，项目无法启动。\n"
        f"Missing dependency `{exc.name}`.\n\n"
        f"当前解释器 / current interpreter: {sys.executable}\n"
        f"项目依赖安装在 .venv（Python 3.11–3.13）中，请用虚拟环境运行：\n"
        f"    {venv_python} -m bilingual_rag.cli <command>\n"
        f"或先激活虚拟环境 / or activate it first:\n"
        f"    .venv\\Scripts\\activate        (Windows)\n"
        f"    source .venv/bin/activate      (macOS / Linux)\n"
        f"Windows 下也可直接使用快捷脚本 / shortcut:  run.cmd <command>\n\n"
        f"如果 .venv 不存在，请先建环境并安装依赖（注意 Python 3.14+ 暂无 "
        f"chromadb/onnxruntime 轮子）：\n"
        f"    python -m venv .venv\n"
        f"    .venv\\Scripts\\python.exe -m pip install -r requirements.txt"
    ) from exc

__all__ = ["Settings", "RagEngine", "Answer", "Citation", "SearchHit"]
__version__ = "1.0.0"
