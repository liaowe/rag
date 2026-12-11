"""Vector store factory: Chroma by default, local numpy store as a fallback.

``chromadb`` 1.x runs its HNSW core in a prebuilt Rust extension.  On some older
x86-64 CPUs that binary crashes the whole interpreter with an access violation
(``0xC0000005``) as soon as a collection is created.  A crash like that cannot be
caught in-process, so before touching chromadb we run a one-off probe in a
subprocess and cache the verdict.  If the probe crashes, the engine switches to
:class:`~bilingual_rag.local_store.LocalVectorStore` and keeps working.

Set ``BRAG_VECTOR_BACKEND=chroma`` to force Chroma or ``=local`` to skip the
probe entirely.

向量库工厂：探测 chromadb，不可用时回退本地 numpy 存储

4、向量与存储：后端选择
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Tuple

from bilingual_rag.local_store import LocalVectorStore
from bilingual_rag.logging_utils import get_logger
from bilingual_rag.store import ChromaStore

logger = get_logger("vectorstore")

PROBE_SCRIPT = """
import chromadb
client = chromadb.EphemeralClient()
collection = client.create_collection("brag_startup_probe")
collection.add(ids=["a", "b"], embeddings=[[1.0, 0.0], [0.0, 1.0]], documents=["a", "b"])
collection.query(query_embeddings=[[1.0, 0.0]], n_results=1)
print("ok")
"""


def _probe_signature() -> str:
    try:
        from importlib.metadata import version

        chromadb_version = version("chromadb")
    except Exception:  # pragma: no cover
        chromadb_version = "missing"
    return f"{chromadb_version}|{sys.version_info[0]}.{sys.version_info[1]}|{sys.executable}"


def probe_chroma(data_dir: Path, timeout: int = 120) -> Tuple[bool, str, bool]:
    """Return ``(usable, detail, cached)`` for the native chromadb core.

    The verdict is cached on disk (keyed by chromadb version + interpreter), so a
    crash discovered once is not re-probed on every start.  ``cached`` lets the
    caller keep the first failure at WARNING level and downgrade later starts to
    INFO (the user has already been told).
    """
    cache_path = Path(data_dir) / "chroma_probe.json"
    signature = _probe_signature()
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("signature") == signature:
                return bool(payload.get("ok")), str(payload.get("detail", "cached")), True
        except (json.JSONDecodeError, OSError):
            pass

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    started = time.time()
    try:
        completed = subprocess.run(
            [sys.executable, "-c", PROBE_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        ok = completed.returncode == 0 and "ok" in (completed.stdout or "")
        if ok:
            detail = "ok"
        elif completed.returncode < 0 or completed.returncode > 0xC0000000:
            detail = (
                "chromadb native core crashed (exit code "
                f"{completed.returncode}); this CPU/build cannot run it"
            )
        else:
            detail = (completed.stderr or completed.stdout or "unknown failure").strip()[-400:]
    except subprocess.TimeoutExpired:
        ok = False
        detail = f"chromadb probe timed out after {timeout}s"
    except Exception as exc:  # pragma: no cover - missing interpreter
        ok = False
        detail = f"chromadb probe failed: {exc}"

    logger.debug("chroma probe ok=%s (%s) in %.1fs", ok, detail, time.time() - started)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"signature": signature, "ok": ok, "detail": detail,
                        "checked_at": time.time()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:  # pragma: no cover
        pass
    return ok, detail, False


def open_store(settings: Any, embeddings: Any, *, allow_mismatch: bool = False):
    """Instantiate the configured vector store, probing chromadb when needed."""
    backend = (getattr(settings, "vector_backend", "auto") or "auto").lower()
    detail = ""

    if backend == "auto":
        usable, detail, cached = probe_chroma(settings.data_dir)
        backend = "chroma" if usable else "local"
        if not usable:
            if cached:
                # already reported on a previous start: don't spam a WARNING forever
                logger.info(
                    "chromadb is unavailable on this machine (%s); using the local numpy "
                    "store. Set vector.backend: local in rag_config.yaml to skip this check.",
                    detail,
                )
            else:
                logger.warning(
                    "chromadb is not usable in this environment (%s). Falling back to the "
                    "local numpy store; set vector.backend: local in rag_config.yaml "
                    "(or BRAG_VECTOR_BACKEND=local) to silence this warning.",
                    detail,
                )

    common = dict(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        allow_mismatch=allow_mismatch,
    )
    if backend == "chroma":
        return ChromaStore(
            embeddings,
            persist_directory=settings.chroma_dir,
            collection_name=settings.collection,
            embedding_space=settings.embedding_space,
            **common,
        )
    return LocalVectorStore(
        embeddings,
        persist_directory=settings.chroma_dir,
        collection_name=settings.collection,
        embedding_space=settings.embedding_space,
        **common,
    )
