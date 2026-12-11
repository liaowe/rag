"""FastAPI service exposing the RAG engine plus a small web UI.

    python -m bilingual_rag.cli serve            # http://127.0.0.1:8000/ui
    uvicorn bilingual_rag.api:app --reload       # alternative

Endpoints
---------
GET  /api/health        liveness + index summary
GET  /api/stats         collection / language / source statistics
POST /api/search        retrieval only                {query, k, lang, source(s)}
POST /api/ask           retrieve + generate           {question, k, lang, source(s)}
POST /api/ask/stream    same, streamed as SSE
POST /api/index         (re)index the input directory {rebuild, force}
GET  /ui                single-page chat UI

8、服务与运维：FastAPI：`/api/health|stats|search|ask|ask/stream|index|index/status|index/plan`；后台索引任务；访问口令校验
"""

from __future__ import annotations

import hmac
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from bilingual_rag.config import Settings
from bilingual_rag.engine import RagEngine
from bilingual_rag.logging_utils import get_logger, setup_logging
from bilingual_rag.store import EmbeddingMismatchError

logger = get_logger("api")

STATIC_DIR = Path(__file__).resolve().parent / "static"

# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="question in Chinese or English")
    k: Optional[int] = Field(None, ge=1, le=50)
    lang: Optional[str] = Field(None, description="filter chunks by language: zh | en | mixed")
    source: Optional[str] = Field(None, description="filter chunks by a single source file")
    sources: Optional[List[str]] = Field(
        None, description="filter chunks by several source files (multi-select); takes precedence over source"
    )
    use_cache: bool = True


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: Optional[int] = Field(None, ge=1, le=50)
    lang: Optional[str] = None
    source: Optional[str] = None
    sources: Optional[List[str]] = None
    expand_neighbors: bool = True


class IndexRequest(BaseModel):
    rebuild: bool = False
    force: bool = False
    prune: bool = True
    # wait=True keeps the synchronous behaviour (used by tests / scripts);
    # the web UI starts a background job and polls /api/index/status.
    wait: bool = False


class IndexJob:
    """Single background indexing job with a pollable status snapshot."""

    def __init__(self, engine: RagEngine) -> None:
        self.engine = engine
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = {
            "state": "idle",
            "started_at": None,
            "finished_at": None,
            "total": 0,
            "current": 0,
            "current_file": "",
            "action": "",
            "chunks_added": 0,
            "chunks_deleted": 0,
            "ocr_pages": 0,
            "rebuild": False,
            "force": False,
            "report": None,
            "error": None,
        }

    # ------------------------------------------------------------------ status
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            data = dict(self._state)
        data["running"] = data["state"] == "running"
        progress = 0.0
        if data["total"]:
            progress = round(min(1.0, data["current"] / data["total"]), 4)
        data["progress"] = progress
        return data

    def is_running(self) -> bool:
        with self._lock:
            return self._state["state"] == "running"

    # ------------------------------------------------------------------- start
    def start(self, *, rebuild: bool, force: bool, prune: bool) -> Dict[str, Any]:
        with self._lock:
            if self._state["state"] == "running":
                raise RuntimeError("索引任务已在运行 / an indexing job is already running")
            self._state.update({
                "state": "running",
                "started_at": time.time(),
                "finished_at": None,
                "total": 0,
                "current": 0,
                "current_file": "",
                "action": "",
                "chunks_added": 0,
                "chunks_deleted": 0,
                "ocr_pages": 0,
                "rebuild": rebuild,
                "force": force,
                "report": None,
                "error": None,
            })
            self._thread = threading.Thread(
                target=self._run, args=(rebuild, force, prune), daemon=True,
                name="brag-index",
            )
            self._thread.start()
        return self.snapshot()

    # -------------------------------------------------------------------- work
    def _on_progress(self, event: Dict[str, Any]) -> None:
        phase = event.get("phase")
        with self._lock:
            if phase == "start":
                self._state["total"] = int(event.get("total") or 0)
            elif phase == "file":
                self._state["current"] = int(event.get("index") or 0)
                self._state["current_file"] = str(event.get("source") or "")
                self._state["action"] = str(event.get("action") or "")
            elif phase == "file_done":
                self._state["chunks_added"] += int(event.get("chunks_added") or 0)
                self._state["chunks_deleted"] += int(event.get("chunks_deleted") or 0)
                self._state["ocr_pages"] += int(event.get("ocr_pages") or 0)
            elif phase == "done":
                report = event.get("report") or {}
                self._state["chunks_added"] = int(report.get("chunks_added") or 0)
                self._state["chunks_deleted"] = int(report.get("chunks_deleted") or 0)
                self._state["ocr_pages"] = int(report.get("ocr_pages") or 0)
                self._state["report"] = report

    def _run(self, rebuild: bool, force: bool, prune: bool) -> None:
        try:
            report = self.engine.index(
                rebuild=rebuild, force=force, prune=prune, progress=self._on_progress
            )
            with self._lock:
                self._state.update({
                    "state": "done",
                    "finished_at": time.time(),
                    "report": report.as_dict(),
                    "current": self._state["total"],
                })
        except Exception as exc:  # pragma: no cover - surfaced through status
            logger.exception("background indexing failed")
            with self._lock:
                self._state.update({
                    "state": "error",
                    "finished_at": time.time(),
                    "error": str(exc),
                })


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #
def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    setup_logging(settings.log_level, colors=settings.log_colors)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("starting API with %s", settings.describe().replace("\n", " | "))
        engine = RagEngine(settings)
        try:
            engine.ensure_ready()
        except Exception as exc:  # pragma: no cover - startup diagnostics
            logger.error("warm-up failed: %s", exc)
        app.state.engine = engine
        app.state.index_job = IndexJob(engine)
        yield
        engine.close()

    app = FastAPI(
        title="bilingual_rag",
        description="Chinese / English RAG over local documents (LangChain 1.2 + Chroma)",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---------------------------------------------------------------- auth
    # Optional access token for /api/*.  The UI is served without a token (it is
    # just static HTML); every API call then carries X-API-Token (or a Bearer
    # header).  api.auth: auto | on | off, api.auth_token: the shared secret.
    auth_token = (settings.api_auth_token or "").strip()
    auth_enabled = settings.auth_enabled

    @app.middleware("http")
    async def require_api_token(request: Request, call_next):
        if (
            not auth_enabled
            or request.method == "OPTIONS"
            or not request.url.path.startswith("/api/")
        ):
            return await call_next(request)
        supplied = (request.headers.get("x-api-token") or "").strip()
        if not supplied:
            authorization = (request.headers.get("authorization") or "").strip()
            if authorization.lower().startswith("bearer "):
                supplied = authorization[7:].strip()
        if not supplied or not hmac.compare_digest(supplied, auth_token):
            logger.debug("rejected %s %s: bad or missing token",
                         request.method, request.url.path)
            return JSONResponse(
                status_code=401,
                content={"detail": "invalid or missing API token"},
                headers={"WWW-Authenticate": 'Bearer realm="bilingual_rag"'},
            )
        return await call_next(request)

    def engine_of(request: Request) -> RagEngine:
        return request.app.state.engine

    def where_of(
        lang: Optional[str],
        source: Optional[str] = None,
        sources: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        clauses: List[Dict[str, Any]] = []
        if lang:
            clauses.append({"lang": lang})
        selected = [item for item in (sources or []) if item]
        if selected:
            clauses.append({"source": {"$in": selected}})
        elif source:
            clauses.append({"source": source})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    # ------------------------------------------------------------------ routes
    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/ui")

    @app.get("/ui", include_in_schema=False)
    def ui() -> FileResponse:
        index = STATIC_DIR / "index.html"
        if not index.exists():
            raise HTTPException(status_code=404, detail="UI not installed")
        return FileResponse(index, media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    def health(request: Request) -> Dict[str, Any]:
        engine = engine_of(request)
        return {
            "status": "ok",
            "chunks": engine.store.count(),
            "backend": engine.store.stats().get("backend", "chroma"),
            "llm": engine.stats().get("llm"),
            "embedding_space": engine.settings.embedding_space,
        }

    @app.get("/api/stats")
    def stats(request: Request) -> Dict[str, Any]:
        return engine_of(request).stats()

    @app.post("/api/search")
    def search(payload: SearchRequest, request: Request) -> Dict[str, Any]:
        engine = engine_of(request)
        hits = engine.search(
            payload.query,
            k=payload.k,
            where=where_of(payload.lang, payload.source, payload.sources),
            expand_neighbors=payload.expand_neighbors,
        )
        return {"query": payload.query, "count": len(hits), "hits": [h.as_dict() for h in hits]}

    @app.post("/api/ask")
    def ask(payload: AskRequest, request: Request) -> Dict[str, Any]:
        engine = engine_of(request)
        answer = engine.ask(
            payload.question,
            k=payload.k,
            where=where_of(payload.lang, payload.source, payload.sources),
            use_cache=payload.use_cache,
        )
        return answer.as_dict()

    @app.post("/api/ask/stream")
    def ask_stream(payload: AskRequest, request: Request) -> StreamingResponse:
        engine = engine_of(request)

        def event_stream():
            try:
                for event in engine.stream_answer(
                    payload.question,
                    k=payload.k,
                    where=where_of(payload.lang, payload.source, payload.sources),
                ):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as exc:  # pragma: no cover - stream errors
                logger.exception("stream failed")
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/index")
    def index(payload: IndexRequest, request: Request) -> Dict[str, Any]:
        engine = engine_of(request)
        job: IndexJob = request.app.state.index_job
        if payload.wait:
            try:
                report = engine.index(
                    rebuild=payload.rebuild, force=payload.force, prune=payload.prune
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return {"state": "done", **report.as_dict()}
        try:
            return job.start(rebuild=payload.rebuild, force=payload.force, prune=payload.prune)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/index/status")
    def index_status(request: Request) -> Dict[str, Any]:
        return request.app.state.index_job.snapshot()

    @app.get("/api/index/plan")
    def index_plan(request: Request, rebuild: bool = False, force: bool = False) -> Dict[str, Any]:
        engine = engine_of(request)
        plan = engine.plan(rebuild=rebuild, force=force)
        to_index = [item for item in plan if item["action"] not in ("unchanged",)]
        return {
            "files": plan,
            "total": len(plan),
            "to_index": len(to_index),
            "unchanged": len(plan) - len(to_index),
            "actions": {action: sum(1 for i in plan if i["action"] == action)
                        for action in {i["action"] for i in plan}},
        }

    @app.exception_handler(EmbeddingMismatchError)
    def embedding_mismatch(_: Request, exc: EmbeddingMismatchError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={"detail": str(exc), "hint": "run: python -m bilingual_rag.cli index --rebuild"},
        )

    return app


app = create_app()


def main() -> None:  # pragma: no cover - convenience entry point
    import uvicorn

    settings = Settings.from_env()
    uvicorn.run(create_app(settings), host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":  # pragma: no cover
    main()
