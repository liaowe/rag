"""Cross-process file locking (Windows ``msvcrt`` / POSIX ``fcntl``).

The local vector store rewrites a single JSONL file, and the API server plus a
CLI command can run at the same time.  Without a lock, two processes would each
write their own in-memory snapshot and silently drop the other's chunks — which
is exactly what "rebuild from the web UI while indexing in a terminal" causes.

3、文档入库：跨进程文件锁，避免并发重建索引丢数据
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional


class LockBusy(RuntimeError):
    """Raised when a non-blocking lock is already held by another process."""


class FileLock:
    """A small advisory lock backed by a one-byte file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: Optional[object] = None

    # ---------------------------------------------------------------- helpers
    def _open(self):
        if not self.path.exists():
            self.path.write_bytes(b"\0")
        return open(self.path, "r+b")

    def acquire(self, blocking: bool = True, timeout: float = 30.0,
                poll: float = 0.15) -> "FileLock":
        handle = self._open()
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._lock(handle)
                self._handle = handle
                return self
            except OSError:
                if not blocking:
                    handle.close()
                    raise LockBusy(f"another process holds {self.path.name}")
                if time.monotonic() >= deadline:
                    handle.close()
                    raise LockBusy(
                        f"timed out waiting for {self.path.name}; "
                        "another bilingual_rag process is writing the index"
                    )
                time.sleep(poll)

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            self._unlock(self._handle)
        finally:
            try:
                self._handle.close()
            finally:
                self._handle = None

    # --------------------------------------------------------------- platform
    def _lock(self, handle) -> None:
        if os.name == "nt":  # pragma: no cover - Windows only
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:  # pragma: no cover - POSIX only
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(self, handle) -> None:
        if os.name == "nt":  # pragma: no cover
            import msvcrt

            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:  # pragma: no cover
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    # -------------------------------------------------------------- context
    def __enter__(self) -> "FileLock":
        # Already acquired explicitly (e.g. ``with FileLock(p).acquire(blocking=False)``).
        return self if self._handle is not None else self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
