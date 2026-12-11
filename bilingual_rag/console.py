"""Console helpers: ANSI/colour handling and safe stdout encoding.

Windows consoles are the usual source of "乱码" (mojibake):

* ANSI escape codes (``\\x1b[32mINFO\\x1b[0m``) are only interpreted by terminals
  with virtual-terminal processing enabled; a legacy ``conhost`` window shows
  them literally as ``[32mINFO[0m``.
* The console code page is usually GBK (936), so forcing UTF-8 output produces
  mojibake for Chinese text.

Therefore colours are **off by default** (``BRAG_LOG_COLORS=1`` enables them) and
stdout is only switched to UTF-8 when it is redirected to a pipe or a file.

日志格式、UTF-8 输出、ANSI 颜色开关
"""

from __future__ import annotations

import os
import sys

_ANSI_ENABLED: bool | None = None


def enable_windows_ansi() -> bool:
    """Try to enable virtual-terminal processing on the Windows console."""
    global _ANSI_ENABLED
    if _ANSI_ENABLED is not None:
        return _ANSI_ENABLED
    if os.name != "nt":
        _ANSI_ENABLED = True
        return True
    try:  # pragma: no cover - platform specific
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = wintypes.DWORD()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            _ANSI_ENABLED = False
            return False
        enable_vt = 0x0004  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        if mode.value & enable_vt:
            _ANSI_ENABLED = True
            return True
        if kernel32.SetConsoleMode(handle, mode.value | enable_vt):
            _ANSI_ENABLED = True
            return True
        _ANSI_ENABLED = False
        return False
    except Exception:  # pragma: no cover
        _ANSI_ENABLED = False
        return False


def console_is_tty() -> bool:
    try:
        return bool(sys.stdout.isatty())
    except Exception:  # pragma: no cover
        return False


def resolve_colors(requested: bool | None = None) -> bool:
    """Decide whether coloured output is safe.

    Order: explicit setting > ``NO_COLOR`` > terminal capability.
    """
    if requested is not None:
        return bool(requested)
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("BRAG_LOG_COLORS", "").lower() in {"1", "true", "yes", "on"}:
        return enable_windows_ansi()
    return False


def configure_stdout() -> None:
    """Make printing safe: keep the console encoding, force UTF-8 for pipes.

    * interactive console: keep whatever encoding it has (GBK shows Chinese
      correctly) but never crash on characters outside it;
    * redirected output (files, pipes, subprocess capture): use UTF-8 so the
      content is unambiguous.
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None:  # pragma: no cover - pythonw
            continue
        try:
            if console_is_tty():
                stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError, OSError):  # pragma: no cover
            pass
