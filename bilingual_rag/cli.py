"""Command line interface.

    python -m bilingual_rag.cli index --rebuild
    python -m bilingual_rag.cli ask "什么是健康档案？"
    python -m bilingual_rag.cli chat
    python -m bilingual_rag.cli search "LLaMA 2 70B parameters"
    python -m bilingual_rag.cli stats
    python -m bilingual_rag.cli check
    python -m bilingual_rag.cli eval
    python -m bilingual_rag.cli serve --port 8000
    python -m bilingual_rag.cli reset --yes
    
8、服务与运维：子命令入口：`index/search/ask/chat/stats/check/config/eval/serve/reset`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from bilingual_rag.config import Settings
from bilingual_rag.logging_utils import get_logger, setup_logging

logger = get_logger("cli")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", metavar="PATH",
                        help="path to rag_config.yaml (default: ./rag_config.yaml or $BRAG_CONFIG)")
    parser.add_argument("--embed-provider", choices=["hash", "api", "local"],
                        help="override embedding provider")
    parser.add_argument("--llm-provider", choices=["none", "api"],
                        help="override llm provider")
    parser.add_argument("--collection", help="Chroma collection name")
    parser.add_argument("-k", "--top-k", type=int, dest="top_k",
                        help="number of chunks to retrieve")
    parser.add_argument("--debug", action="store_true", help="verbose logging")


def _settings(args: argparse.Namespace) -> Settings:
    overrides: Dict[str, Any] = {}
    if getattr(args, "embed_provider", None):
        overrides["embed_provider"] = args.embed_provider
    if getattr(args, "llm_provider", None):
        overrides["llm_provider"] = args.llm_provider
    if getattr(args, "collection", None):
        overrides["collection"] = args.collection
    if getattr(args, "top_k", None):
        overrides["top_k"] = args.top_k
    if getattr(args, "debug", False):
        overrides["log_level"] = "DEBUG"
    config = Path(args.config) if getattr(args, "config", None) else None
    settings = Settings.from_env(config=config, **overrides)
    setup_logging(settings.log_level, colors=settings.log_colors)
    return settings


def _engine(args: argparse.Namespace):
    from bilingual_rag.engine import RagEngine

    return RagEngine(_settings(args))


def _build_where(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    where: Dict[str, Any] = {}
    if getattr(args, "source", None):
        where["source"] = args.source
    if getattr(args, "lang", None) and args.lang != "auto":
        where["lang"] = args.lang
    return where or None


def _print(text: str = "") -> None:
    try:
        from rich.console import Console

        Console().print(text, markup=False, highlight=False)
    except Exception:  # pragma: no cover
        print(text)


def _ensure_utf8_stdout() -> None:
    """Make console output safe (keeps GBK on interactive Windows consoles)."""
    from bilingual_rag.console import configure_stdout

    configure_stdout()


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_index(args: argparse.Namespace) -> int:
    engine = _engine(args)
    files = [Path(p) for p in args.files] if args.files else None

    if args.dry_run:
        plan = engine.plan(files=files, rebuild=args.rebuild, force=args.force)
        todo = [item for item in plan if item["action"] != "unchanged"]
        _print(f"增量索引计划（共 {len(plan)} 个文件，需处理 {len(todo)} 个）:")
        for item in plan:
            chunks = item.get("chunks_in_store", 0)
            _print(f"  [{item['action']:<14}] {item['source']}  (已入库 {chunks} 块)")
        if not todo:
            _print("\n所有文件均已是最新，无需重建。")
        return 0

    report = engine.index(files=files, rebuild=args.rebuild, force=args.force, prune=not args.no_prune)
    _print(report.render())
    if report.skipped_files:
        _print("\nSkipped:")
        for item in report.skipped_files:
            _print(f"  - {item}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    engine = _engine(args)
    hits = engine.search(args.query, k=args.top_k, where=_build_where(args))
    if args.json:
        print(json.dumps([hit.as_dict() for hit in hits], ensure_ascii=False, indent=2))
        return 0 if hits else 1
    if not hits:
        _print("No results. Did you run `index`?")
        return 1
    for rank, hit in enumerate(hits, start=1):
        location = hit.source + (f" p.{hit.page}" if hit.page else "")
        tag = "neighbor" if hit.neighbor else hit.lang
        _print(f"\n[{rank}] score={hit.score:.4f}  {location}  ({tag})")
        snippet = hit.text if args.full else hit.text[:400].replace("\n", " ")
        _print(snippet)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    engine = _engine(args)
    answer = engine.ask(
        args.question,
        k=args.top_k,
        where=_build_where(args),
        lang=None if args.lang == "auto" else args.lang,
        use_cache=not args.no_cache,
    )
    if args.json:
        print(json.dumps(answer.as_dict(), ensure_ascii=False, indent=2))
        return 0
    _print(answer.render(show_contexts=args.show_context))
    if args.show_context:
        for index, ctx in enumerate(answer.contexts, start=1):
            _print(f"\n--- context {index} ({ctx['source']} p.{ctx['page']}) ---")
            _print(ctx["text"])
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    engine = _engine(args)
    engine.ensure_ready()
    stats = engine.stats()
    _print("bilingual_rag chat — 输入问题开始对话，命令：/exit /clear /k N /sources /stats")
    _print(f"collection={stats['collection']} chunks={stats['chunks']} llm={stats['llm']}")
    history: List[Dict[str, str]] = []
    top_k = args.top_k or engine.settings.top_k

    while True:
        try:
            question = input("\n你 / You > ").strip()
        except (EOFError, KeyboardInterrupt):
            _print()
            break
        if not question:
            continue
        if question.lower() in {"/exit", "/quit", "exit", "quit"}:
            break
        if question.lower() == "/clear":
            history.clear()
            engine._answer_cache.clear()
            _print("history cleared")
            continue
        if question.lower() == "/stats":
            _print(json.dumps(engine.stats(), ensure_ascii=False, indent=2))
            continue
        if question.lower().startswith("/k "):
            try:
                top_k = max(1, int(question.split()[1]))
                _print(f"top_k = {top_k}")
            except (IndexError, ValueError):
                _print("usage: /k 5")
            continue
        if question.lower() == "/sources":
            _print(json.dumps(engine.store.sources(), ensure_ascii=False, indent=2))
            continue

        answer = engine.ask(question, k=top_k, history=history or None)
        _print("\n" + answer.text.strip())
        if answer.citations:
            _print("\nSources / 参考资料:")
            for cite in answer.citations:
                location = cite.source + (f" p.{cite.page}" if cite.page else "")
                _print(f"  {cite.marker} {location}  ({cite.score:.3f})")
        if args.show_timing:
            _print(f"\n[{answer.mode}] retrieval={answer.retrieval_ms:.0f}ms "
                   f"generation={answer.generation_ms:.0f}ms total={answer.total_ms:.0f}ms")
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer.text})
        if len(history) > 12:
            history = history[-12:]
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    settings = _settings(args)
    _print(settings.describe())
    data = settings.to_dict()
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    _print("\n生效配置 / effective settings:")
    for key in sorted(data):
        _print(f"  {key:22s} = {data[key]}")

    sources = getattr(settings, "config_sources", {})
    _print("\n配置来源 / where values come from:")
    _print(f"  file     : {settings.config_file or '(none)'}"
           f"  ({len(sources.get('file', []))} keys)")
    _print(f"  env/.env : {', '.join(sources.get('env', [])) or '-'}")
    _print(f"  cli      : {', '.join(sources.get('explicit', [])) or '-'}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    engine = _engine(args)
    stats = engine.stats()
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0
    _print("Knowledge base / 知识库")
    _print(f"  collection      : {stats['collection']}")
    _print(f"  backend         : {stats.get('backend', 'chroma')}")
    _print(f"  chunks          : {stats['chunks']}")
    _print(f"  documents       : {stats['documents']}")
    _print(f"  embedding space : {stats['embedding_space']} (dim={stats['dim']})")
    _print(f"  llm             : {stats['llm']}")
    _print(f"  storage         : {stats['persist_directory']}")
    _print(f"  by language     : {stats['by_language']}")
    if stats["by_source"]:
        _print("  sources / 文件:")
        for source, count in sorted(stats["by_source"].items()):
            _print(f"    - {source}: {count} chunks")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    settings = _settings(args)
    _print(settings.describe())
    problems: List[str] = []
    try:
        from importlib.metadata import version

        import chromadb  # noqa: F401  (import check: native bindings must load)
        import langchain
        import langchain_chroma  # noqa: F401
        import langchain_core
        import langchain_openai  # noqa: F401
        import pypdf  # noqa: F401

        _print(f"\n  langchain      : {langchain.__version__}")
        _print(f"  langchain-core : {langchain_core.__version__}")
        _print(f"  langchain-chroma: {version('langchain-chroma')}")
        _print(f"  langchain-openai: {version('langchain-openai')}")
        _print(f"  chromadb       : {chromadb.__version__}")
        _print(f"  pypdf          : {version('pypdf')}")
    except Exception as exc:  # pragma: no cover
        problems.append(f"missing dependency: {exc}")

    try:
        from bilingual_rag.vectorstore import probe_chroma

        if settings.vector_backend == "local":
            _print("  vector backend : local (forced by config)")
        else:
            usable, detail, _cached = probe_chroma(settings.data_dir)
            if usable:
                _print("  vector backend : chromadb (native core OK)")
            else:
                _print(f"  vector backend : local fallback — {detail}")
        _print(
            "  api auth       : "
            + ("on (X-API-Token required for /api/*)" if settings.auth_enabled else "off")
        )
    except Exception as exc:  # pragma: no cover
        problems.append(f"vector backend probe failed: {exc}")

    try:
        from bilingual_rag.embeddings import build_embeddings

        embeddings = build_embeddings(settings)
        vector = embeddings.embed_query("健康档案 health record")
        _print(f"  embedding check: OK (dim={len(vector)})")
    except Exception as exc:
        problems.append(f"embedding backend not usable: {exc}")

    if settings.ocr_mode == "off":
        _print("  ocr backend    : disabled (BRAG_OCR_MODE=off)")
    else:
        try:
            from bilingual_rag.ocr import OcrEngine

            ocr = OcrEngine(
                cache_dir=settings.ocr_cache_dir,
                dpi=settings.ocr_dpi,
                lang=settings.ocr_lang,
                backend=settings.ocr_backend,
                tesseract_cmd=getattr(settings, "tesseract_cmd", None),
            )
            backend = ocr.backend()
            _print(f"  ocr backend    : {backend.name} (lang={settings.ocr_lang}, "
                   f"dpi={settings.ocr_dpi}, mode={settings.ocr_mode})")
        except Exception as exc:
            _print(f"  ocr backend    : unavailable — {exc}")
            _print("                   扫描版 PDF 将无法入库，安装：pip install -r requirements-ocr.txt")

    if settings.llm_provider == "api" and not settings.llm_api_key:
        problems.append("BRAG_LLM_PROVIDER=api but BRAG_LLM_API_KEY is empty")
    elif settings.llm_provider == "api":
        _check_llm_endpoint(settings, problems)
    else:
        _print("  llm backend    : extractive (no LLM configured)")

    files = sorted(settings.input_dir.glob("*")) if settings.input_dir.exists() else []
    _print(f"  input files    : {len(files)} in {settings.input_dir}")

    if problems:
        _print("\nProblems / 待处理:")
        for problem in problems:
            _print(f"  - {problem}")
        return 1
    _print("\nAll checks passed. 一切正常。")
    return 0


def _check_llm_endpoint(settings: Settings, problems: List[str]) -> None:
    """Verify an OpenAI-compatible chat endpoint and the configured model id."""
    import httpx

    base_url = (settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
    _print(f"  llm backend    : {settings.llm_model} @ {base_url}")
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            timeout=20.0,
        )
    except Exception as exc:
        problems.append(f"LLM endpoint unreachable ({base_url}): {exc}")
        return
    if response.status_code >= 400:
        problems.append(
            f"LLM endpoint returned HTTP {response.status_code}: "
            f"{response.text[:160]} (check BRAG_LLM_API_KEY)"
        )
        return
    try:
        models = [item.get("id", "") for item in (response.json().get("data") or [])]
    except Exception:
        models = []
    _print(f"  llm models     : {', '.join(models[:6]) or 'n/a'}"
           + (f" (+{len(models) - 6} more)" if len(models) > 6 else ""))
    if models and settings.llm_model not in models:
        problems.append(
            f"configured model {settings.llm_model!r} is not listed by the endpoint; "
            f"available: {', '.join(models[:8])}"
        )


def cmd_eval(args: argparse.Namespace) -> int:
    from bilingual_rag.evaluation import run_evaluation

    engine = _engine(args)
    report = run_evaluation(
        engine,
        Path(args.questions),
        k=args.top_k or engine.settings.top_k,
        do_answers=not args.retrieval_only,
    )
    report.print_summary()
    if args.json:
        Path(args.json).write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _print(f"\nreport written to {args.json}")
    return 0 if report.hit_rate > 0 else 1


def _lan_ip() -> str:
    """Best-effort primary LAN IPv4 address (no traffic is actually sent)."""
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:  # pragma: no cover - offline / no DNS
            return ""


def cmd_serve(args: argparse.Namespace) -> int:
    settings = _settings(args)
    try:
        import uvicorn
    except ImportError:  # pragma: no cover
        _print("uvicorn is required: pip install -r requirements.txt")
        return 1

    from bilingual_rag.api import create_app

    host = args.host or settings.api_host
    port = args.port or settings.api_port

    app = create_app(settings)
    _print(f"bilingual_rag API on http://{host}:{port}  (UI: /ui)")
    _print(f"  local : http://127.0.0.1:{port}/ui")
    if host in ("0.0.0.0", "::", ""):
        lan_ip = _lan_ip()
        if lan_ip:
            _print(f"  LAN   : http://{lan_ip}:{port}/ui 【局域网内其他设备访问该地址】")
    if settings.auth_enabled:
        _print("  auth  : ON  (UI 首次访问需输入口令；接口用 X-API-Token / Bearer)")
    else:
        _print("  auth  : off (api.auth_token 为空)")
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=settings.log_level.lower(),
        use_colors=settings.log_colors,
    )
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    if not args.yes:
        _print("This deletes the whole index. Re-run with --yes to confirm.")
        return 1
    engine = _engine(args)
    engine.reset()
    _print("index cleared.")
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bilingual_rag.cli",
        description="Bilingual (Chinese/English) RAG over local documents.",
    )
    sub = parser.add_subparsers(dest="command")

    p_index = sub.add_parser("index", help="parse, chunk, embed and store documents")
    _add_common(p_index)
    p_index.add_argument("--rebuild", action="store_true", help="drop the index and start over")
    p_index.add_argument("--force", action="store_true", help="re-index unchanged files too")
    p_index.add_argument("--no-prune", action="store_true", help="keep chunks of deleted files")
    p_index.add_argument("--dry-run", action="store_true",
                         help="show what would be indexed (new/changed/missing) and exit")
    p_index.add_argument("--files", nargs="+", help="index only these files")
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser("search", help="retrieval only (no generation)")
    _add_common(p_search)
    p_search.add_argument("query")
    p_search.add_argument("--source", help="filter by source file")
    p_search.add_argument("--lang", choices=["auto", "zh", "en", "mixed"], default="auto")
    p_search.add_argument("--json", action="store_true")
    p_search.add_argument("--full", action="store_true", help="print full chunk text")
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="ask one question")
    _add_common(p_ask)
    p_ask.add_argument("question")
    p_ask.add_argument("--source", help="filter by source file")
    p_ask.add_argument("--lang", choices=["auto", "zh", "en", "mixed"], default="auto")
    p_ask.add_argument("--json", action="store_true")
    p_ask.add_argument("--show-context", action="store_true")
    p_ask.add_argument("--no-cache", action="store_true")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="interactive multi-turn chat")
    _add_common(p_chat)
    p_chat.add_argument("--show-timing", action="store_true")
    p_chat.set_defaults(func=cmd_chat)

    p_stats = sub.add_parser("stats", help="show knowledge base statistics")
    _add_common(p_stats)
    p_stats.add_argument("--json", action="store_true")
    p_stats.set_defaults(func=cmd_stats)

    p_config = sub.add_parser("config", help="show the effective configuration and its sources")
    _add_common(p_config)
    p_config.add_argument("--json", action="store_true")
    p_config.set_defaults(func=cmd_config)

    p_check = sub.add_parser("check", help="validate configuration and dependencies")
    _add_common(p_check)
    p_check.set_defaults(func=cmd_check)

    p_eval = sub.add_parser("eval", help="run the retrieval/answer evaluation set")
    _add_common(p_eval)
    p_eval.add_argument("--questions", default=str(Path(__file__).resolve().parent.parent /
                                                 "eval" / "questions.jsonl"))
    p_eval.add_argument("--json", help="write the report as JSON")
    p_eval.add_argument("--retrieval-only", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_serve = sub.add_parser("serve", help="start the FastAPI service + web UI")
    _add_common(p_serve)
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.set_defaults(func=cmd_serve)

    p_reset = sub.add_parser("reset", help="delete the whole index")
    _add_common(p_reset)
    p_reset.add_argument("--yes", action="store_true")
    p_reset.set_defaults(func=cmd_reset)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ensure_utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    if args.command == "serve":
        settings = _settings(args)
        if args.host is None:
            args.host = settings.api_host
        if args.port is None:
            args.port = settings.api_port
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover
        _print("\ninterrupted")
        return 130
    except Exception as exc:
        if getattr(args, "debug", False):
            raise
        _print(f"error: {exc}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
