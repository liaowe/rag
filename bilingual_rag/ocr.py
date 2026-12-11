"""OCR support for scanned PDFs (pages without a text layer).

Two back ends are supported:

``windows``
    ``Windows.Media.Ocr`` through the ``winsdk`` package.  No extra binary, no
    admin rights, works offline and on old CPUs (it does not need AVX2), and on
    a Chinese Windows install the ``zh-Hans-CN`` recogniser is available.
    This is the default on Windows.
``tesseract``
    ``pytesseract`` + a Tesseract binary (``BRAG_TESSERACT_CMD`` or on PATH).
    Useful on Linux/macOS or when Tesseract is already installed.

Pages are rendered with ``pypdfium2`` at ``BRAG_OCR_DPI`` (default 200) and the
recognised text is cached per document hash in ``data/ocr_cache/`` so that
re-indexing does not OCR the same page twice.

3、文档入库：扫描版 PDF 的 Windows OCR（`winsdk`）或 Tesseract，结果缓存 `data/ocr_cache`
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from bilingual_rag.logging_utils import get_logger

logger = get_logger("ocr")


class OcrUnavailable(RuntimeError):
    """Raised when no OCR back end can be initialised."""


# --------------------------------------------------------------------------- #
# Back ends
# --------------------------------------------------------------------------- #
class WindowsOcr:
    """Windows.Media.Ocr backend (Windows 10+)."""

    name = "windows"

    def __init__(self, lang_tag: str = "zh-Hans-CN") -> None:
        try:
            from winsdk.windows.media.ocr import OcrEngine  # noqa: F401
        except ImportError as exc:  # pragma: no cover - platform specific
            raise OcrUnavailable(
                "Windows OCR needs the 'winsdk' package: pip install winsdk"
            ) from exc
        self.lang_tag = lang_tag
        self._engine = None

    # ---------------------------------------------------------------- helpers
    def _get_engine(self):
        if self._engine is None:
            from winsdk.windows.globalization import Language
            from winsdk.windows.media.ocr import OcrEngine

            engine = None
            for tag in (self.lang_tag, "zh-Hans-CN", "zh-Hans", "en-US"):
                if not tag:
                    continue
                try:
                    engine = OcrEngine.try_create_from_language(Language(tag))
                except Exception:  # pragma: no cover - unsupported tag
                    engine = None
                if engine is not None:
                    logger.info("Windows OCR recogniser: %s", tag)
                    break
            if engine is None:
                engine = OcrEngine.try_create_from_user_profile_languages()
            if engine is None:
                raise OcrUnavailable("no Windows OCR recogniser is installed")
            self._engine = engine
        return self._engine

    async def _recognize_file(self, engine, png_path: Path) -> str:
        from winsdk.windows.graphics.imaging import BitmapDecoder
        from winsdk.windows.storage import FileAccessMode, StorageFile

        storage_file = await StorageFile.get_file_from_path_async(str(png_path.resolve()))
        stream = await storage_file.open_async(FileAccessMode.READ)
        decoder = await BitmapDecoder.create_async(stream)
        bitmap = await decoder.get_software_bitmap_async()
        result = await engine.recognize_async(bitmap)
        return "\n".join(line.text for line in result.lines)

    def recognize_many(self, png_paths: Sequence[Path]) -> List[str]:
        import asyncio

        engine = self._get_engine()

        async def run() -> List[str]:
            texts: List[str] = []
            for path in png_paths:
                try:
                    texts.append(await self._recognize_file(engine, path))
                except Exception as exc:  # pragma: no cover - decode issues
                    logger.warning("Windows OCR failed on %s: %s", path.name, exc)
                    texts.append("")
            return texts

        return asyncio.run(run())

    def available(self) -> bool:
        try:
            self._get_engine()
            return True
        except Exception:
            return False


class TesseractOcr:
    """pytesseract backend (requires the Tesseract binary)."""

    name = "tesseract"

    def __init__(self, cmd: Optional[str] = None, lang: str = "chi_sim+eng") -> None:
        try:
            import pytesseract
        except ImportError as exc:  # pragma: no cover
            raise OcrUnavailable(
                "Tesseract OCR needs: pip install pytesseract pillow\n"
                "and a Tesseract binary (https://github.com/UB-Mannheim/tesseract)"
            ) from exc
        from PIL import Image  # noqa: F401

        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        self._pytesseract = pytesseract
        self.lang = lang
        try:
            self.available()
        except Exception as exc:
            raise OcrUnavailable(str(exc)) from exc

    def available(self) -> bool:
        self._pytesseract.get_tesseract_version()
        return True

    def recognize_many(self, png_paths: Sequence[Path]) -> List[str]:
        from PIL import Image

        texts: List[str] = []
        for path in png_paths:
            try:
                with Image.open(path) as image:
                    texts.append(self._pytesseract.image_to_string(image, lang=self.lang))
            except Exception as exc:  # pragma: no cover
                logger.warning("Tesseract failed on %s: %s", path.name, exc)
                texts.append("")
        return texts


# --------------------------------------------------------------------------- #
# Facade
# --------------------------------------------------------------------------- #
@dataclass
class OcrResult:
    pages: Dict[int, str] = field(default_factory=dict)
    backend: str = ""
    from_cache: bool = False
    elapsed_s: float = 0.0

    @property
    def text(self) -> str:
        return "\n".join(self.pages[k] for k in sorted(self.pages))


class OcrEngine:
    """Renders PDF pages, recognises text and caches the result."""

    def __init__(
        self,
        cache_dir: Path,
        dpi: int = 200,
        lang: str = "zh-Hans-CN",
        backend: str = "auto",
        tesseract_cmd: Optional[str] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.lang = lang
        self.requested_backend = backend
        self.tesseract_cmd = tesseract_cmd
        self._backend = None

    # ---------------------------------------------------------------- backend
    def backend(self):
        if self._backend is not None:
            return self._backend
        order = [self.requested_backend] if self.requested_backend not in ("auto", "") else []
        if not order:
            import sys

            order = ["windows", "tesseract"] if sys.platform == "win32" else ["tesseract"]
        errors: List[str] = []
        for candidate in order:
            try:
                if candidate == "windows":
                    self._backend = WindowsOcr(self.lang)
                elif candidate == "tesseract":
                    self._backend = TesseractOcr(self.tesseract_cmd)
                else:
                    errors.append(f"unknown OCR backend {candidate!r}")
                    continue
                logger.info("OCR backend ready: %s", self._backend.name)
                return self._backend
            except OcrUnavailable as exc:
                errors.append(f"{candidate}: {exc}")
        raise OcrUnavailable("; ".join(errors) or "no OCR backend available")

    def available(self) -> bool:
        try:
            self.backend()
            return True
        except OcrUnavailable:
            return False

    # ------------------------------------------------------------------- cache
    def _cache_path(self, doc_hash: str) -> Path:
        return self.cache_dir / f"{doc_hash}-{self.dpi}.json"

    def _load_cache(self, doc_hash: str) -> Optional[Dict[int, str]]:
        path = self._cache_path(doc_hash)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return {int(k): v for k, v in payload.get("pages", {}).items()}

    def _save_cache(self, doc_hash: str, pages: Dict[int, str], backend: str) -> None:
        path = self._cache_path(doc_hash)
        try:
            path.write_text(
                json.dumps(
                    {"dpi": self.dpi, "backend": backend, "pages": {str(k): v for k, v in pages.items()}},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError as exc:  # pragma: no cover
            logger.warning("could not write OCR cache: %s", exc)

    # -------------------------------------------------------------------- main
    def ocr_pdf_pages(
        self,
        pdf_path: Path,
        doc_hash: str,
        page_numbers: Sequence[int],
    ) -> OcrResult:
        """OCR the given 1-based page numbers of a PDF."""
        started = time.perf_counter()
        page_numbers = sorted({int(p) for p in page_numbers if int(p) > 0})
        if not page_numbers:
            return OcrResult(backend="", from_cache=False)

        cached = self._load_cache(doc_hash) or {}
        missing = [p for p in page_numbers if p not in cached or not cached[p].strip()]
        backend = self.backend()

        if missing:
            import pypdfium2 as pdfium

            pdf = pdfium.PdfDocument(str(pdf_path))
            try:
                texts: Dict[int, str] = {}
                with tempfile.TemporaryDirectory(prefix="brag_ocr_") as tmp:
                    png_paths: List[Path] = []
                    valid_pages: List[int] = []
                    for page_number in missing:
                        if page_number > len(pdf):
                            continue
                        page = pdf[page_number - 1]
                        bitmap = page.render(scale=self.dpi / 72)
                        png_path = Path(tmp) / f"page_{page_number}.png"
                        bitmap.to_pil().save(png_path)
                        png_paths.append(png_path)
                        valid_pages.append(page_number)
                    recognised = backend.recognize_many(png_paths)
                    for page_number, text in zip(valid_pages, recognised):
                        texts[page_number] = text
                cached.update({k: v for k, v in texts.items() if v})
                self._save_cache(doc_hash, cached, backend.name)
            finally:
                pdf.close()

        result = OcrResult(
            pages={p: cached.get(p, "") for p in page_numbers if cached.get(p)},
            backend=backend.name,
            from_cache=not missing,
            elapsed_s=time.perf_counter() - started,
        )
        logger.info(
            "OCR %s pages=%s backend=%s cached=%s %.1fs",
            Path(pdf_path).name,
            page_numbers,
            backend.name,
            result.from_cache,
            result.elapsed_s,
        )
        return result
