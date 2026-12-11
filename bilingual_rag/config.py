"""Configuration for the bilingual RAG project.

Sources, lowest priority first:

1. dataclass defaults in :class:`Settings`
2. ``rag_config.yaml`` (structured settings: paths, vector store, chunking,
   embeddings, retrieval, OCR, API) — override the path with ``BRAG_CONFIG``
3. environment variables / ``.env`` (secrets and machine-specific overrides)
4. explicit keyword arguments (``Settings.from_env(chunk_size=400)``)

Relative paths inside the YAML file are resolved against the YAML file's own
directory, so a config can be moved together with its data.

``${VAR}`` / ``${VAR:-default}`` placeholders inside YAML values are expanded
from the environment, which keeps API keys in ``.env`` instead of the YAML::

    llm:
      api_key: ${BRAG_LLM_API_KEY}
      
`Settings`：默认值、YAML/环境变量合并、校验；`describe()` 输出最终配置
"""

from __future__ import annotations

import os
import re
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Project root = the directory that contains this package (i.e. .../rag).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_CONFIG_NAME = "rag_config.yaml"

_DOTENV_LOADED = False
_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Raised when the YAML configuration cannot be used."""


# --------------------------------------------------------------------------- #
# .env loading
# --------------------------------------------------------------------------- #
def _load_dotenv_once() -> None:
    """Load ``<project>/.env`` (if present) without overriding real env vars."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:  # pragma: no cover - python-dotenv is a hard requirement
        _parse_dotenv_fallback(env_path)


def _parse_dotenv_fallback(path: Path) -> None:  # pragma: no cover - safety net
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


# --------------------------------------------------------------------------- #
# Env helpers
# --------------------------------------------------------------------------- #
def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    try:
        return float(value) if value is not None else default
    except ValueError:
        return default


def _first_env(*names: str) -> Optional[str]:
    for name in names:
        value = _env(name)
        if value:
            return value
    return None


def _expand_vars(value: Any) -> Any:
    """Expand ``${VAR}`` / ``${VAR:-default}`` placeholders in strings."""
    if isinstance(value, str):
        return _VAR_RE.sub(
            lambda match: os.environ.get(match.group(1), match.group(2) or ""), value
        )
    if isinstance(value, list):
        return [_expand_vars(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_vars(item) for key, item in value.items()}
    return value


# --------------------------------------------------------------------------- #
# YAML schema: section -> {yaml key: Settings field}
# --------------------------------------------------------------------------- #
_SECTION_FIELDS: Dict[str, Dict[str, str]] = {
    "paths": {
        "project_root": "project_root",
        "input_dir": "input_dir",
        "data_dir": "data_dir",
        "chroma_dir": "chroma_dir",
        "ocr_cache_dir": "ocr_cache_dir",
    },
    "collection": {
        "name": "collection",
        "backend": "vector_backend",
    },
    "chunking": {
        "chunk_size": "chunk_size",
        "chunk_overlap": "chunk_overlap",
        "min_chunk_tokens": "min_chunk_tokens",
        "max_chunk_chars": "max_chunk_chars",
        "add_context_header": "add_context_header",
        "strip_boilerplate": "strip_boilerplate",
        "suffixes": "supported_suffixes",
    },
    "embedding": {
        "provider": "embed_provider",
        "model": "embed_model",
        "dim": "embed_dim",
        "batch_size": "embed_batch_size",
        "device": "embed_device",
        "normalize": "embed_normalize",
        "base_url": "embed_base_url",
        "api_key": "embed_api_key",
    },
    "llm": {
        "provider": "llm_provider",
        "model": "llm_model",
        "base_url": "llm_base_url",
        "api_key": "llm_api_key",
        "temperature": "llm_temperature",
        "max_tokens": "llm_max_tokens",
        "timeout": "llm_timeout",
        "grounded_only": "grounded_only",
        "thinking": "thinking",
    },
    "retrieval": {
        "top_k": "top_k",
        "candidate_k": "candidate_k",
        "fusion": "fusion",
        "alpha": "alpha",
        "rrf_k": "rrf_k",
        "use_bm25": "use_bm25",
        "use_mmr": "use_mmr",
        "mmr_lambda": "mmr_lambda",
        "lang_boost": "lang_boost",
        "neighbor_window": "neighbor_window",
        "max_context_chars": "max_context_chars",
        "answer_cache_size": "answer_cache_size",
        "query_expansion": "query_expansion",
        "expansion_count": "expansion_count",
        "rerank": "rerank",
        "rerank_candidates": "rerank_candidates",
        "min_score": "min_score",
        "agentic_retrieval": "agentic_retrieval",
        "per_entity_k": "per_entity_k",
        "timeline_mode": "timeline_mode",
        "entity_discovery": "entity_discovery",
        "timeline_meeting": "timeline_meeting",
        "enumeration": "enumeration",
        "enum_scan_limit": "enum_scan_limit",
        "enum_max_batches": "enum_max_batches",
    },
    "ocr": {
        "mode": "ocr_mode",
        "backend": "ocr_backend",
        "dpi": "ocr_dpi",
        "min_chars": "ocr_min_chars",
        "lang": "ocr_lang",
        "cache_dir": "ocr_cache_dir",
        "tesseract_cmd": "tesseract_cmd",
    },
    "api": {
        "host": "api_host",
        "port": "api_port",
        "auth": "api_auth",
        "auth_token": "api_auth_token",
    },
    "logging": {
        "level": "log_level",
        "colors": "log_colors",
    },
}

_PATH_FIELDS = {"project_root", "input_dir", "data_dir", "chroma_dir", "ocr_cache_dir"}
_TUPLE_FIELDS = {"supported_suffixes"}


# --------------------------------------------------------------------------- #
# Coercion helpers
# --------------------------------------------------------------------------- #
def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _as_path(value: Any, base: Path) -> Optional[Path]:
    if value is None or str(value).strip() == "":
        return None
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path)


def _coerce(field_name: str, value: Any, base: Path) -> Any:
    """Convert a YAML/env value to the type declared by the dataclass field."""
    if value is None:
        return None
    if field_name in _PATH_FIELDS:
        return _as_path(value, base)
    if field_name in _TUPLE_FIELDS:
        if isinstance(value, (list, tuple)):
            return tuple(str(item) for item in value)
        return tuple(part.strip() for part in str(value).split(",") if part.strip())
    default = _field_defaults().get(field_name)
    if isinstance(default, bool):
        return _as_bool(value)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, tuple):
        return tuple(value) if isinstance(value, (list, tuple)) else (str(value),)
    if isinstance(value, (int, float, bool, str)):
        return value
    return str(value)


def _field_defaults() -> Dict[str, Any]:
    return {
        item.name: (item.default if item.default is not MISSING else None)
        for item in fields(Settings) if item.name != "extra"
    }


# --------------------------------------------------------------------------- #
# YAML loading
# --------------------------------------------------------------------------- #
def resolve_config_path(explicit: Optional[Path] = None) -> Optional[Path]:
    """Priority: explicit argument > ``BRAG_CONFIG`` > ``<project>/rag_config.yaml``."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_path = _env("BRAG_CONFIG")
    if env_path:
        return Path(env_path).expanduser().resolve()
    candidate = PROJECT_ROOT / APP_CONFIG_NAME
    return candidate if candidate.exists() else None


def load_config_file(path: Optional[Path], warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    """Read the YAML file and return ``{Settings field: coerced value}``."""
    warnings = warnings if warnings is not None else []
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        warnings.append(f"config file not found: {path} (using defaults)")
        return {}
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - pyyaml is a hard requirement
        raise ConfigError("PyYAML is required to read rag_config.yaml: pip install pyyaml") from exc
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")

    raw = _expand_vars(raw)
    base = path.parent
    values: Dict[str, Any] = {}
    known_fields = set(_field_defaults())

    for section, section_value in raw.items():
        if section.startswith("_"):  # comment-style keys
            continue
        mapping = _SECTION_FIELDS.get(str(section))
        if mapping is None:
            warnings.append(f"unknown config section '{section}' in {path.name}")
            continue
        if section_value is None:
            continue
        if not isinstance(section_value, dict):
            warnings.append(f"section '{section}' in {path.name} must be a mapping")
            continue
        for key, value in section_value.items():
            field_name = mapping.get(str(key))
            if field_name is None:
                warnings.append(f"unknown config key '{section}.{key}' in {path.name}")
                continue
            if field_name not in known_fields:  # pragma: no cover - schema drift guard
                warnings.append(f"'{section}.{key}' maps to unknown field '{field_name}'")
                continue
            try:
                values[field_name] = _coerce(field_name, value, base)
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"invalid value for '{section}.{key}' in {path.name}: {value!r} ({exc})"
                ) from exc
    return values


# --------------------------------------------------------------------------- #
# Environment overrides
# --------------------------------------------------------------------------- #
def _env_field_values(base: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Collect only the settings that are explicitly present in the environment."""
    values: Dict[str, Any] = {}

    def take(field_name: str, *names: str) -> None:
        for name in names:
            raw = _env(name)
            if raw is not None:
                try:
                    values[field_name] = _coerce(field_name, raw, base)
                except (TypeError, ValueError):
                    values[field_name] = raw
                return

    # paths
    take("input_dir", "BRAG_INPUT_DIR")
    take("data_dir", "BRAG_DATA_DIR")
    take("chroma_dir", "BRAG_CHROMA_DIR")
    take("ocr_cache_dir", "BRAG_OCR_CACHE_DIR")
    # store / chunking
    take("collection", "BRAG_COLLECTION")
    take("vector_backend", "BRAG_VECTOR_BACKEND")
    take("chunk_size", "BRAG_CHUNK_SIZE")
    take("chunk_overlap", "BRAG_CHUNK_OVERLAP")
    take("min_chunk_tokens", "BRAG_MIN_CHUNK_TOKENS")
    take("max_chunk_chars", "BRAG_MAX_CHUNK_CHARS")
    take("add_context_header", "BRAG_ADD_CONTEXT_HEADER")
    take("strip_boilerplate", "BRAG_STRIP_BOILERPLATE")
    # OCR
    take("ocr_mode", "BRAG_OCR_MODE")
    take("ocr_backend", "BRAG_OCR_BACKEND")
    take("ocr_dpi", "BRAG_OCR_DPI")
    take("ocr_min_chars", "BRAG_OCR_MIN_CHARS")
    take("ocr_lang", "BRAG_OCR_LANG")
    take("tesseract_cmd", "BRAG_TESSERACT_CMD")
    # embeddings
    take("embed_provider", "BRAG_EMBED_PROVIDER")
    take("embed_model", "BRAG_EMBED_MODEL")
    take("embed_base_url", "BRAG_EMBED_BASE_URL", "OPENAI_BASE_URL")
    take("embed_api_key", "BRAG_EMBED_API_KEY", "OPENAI_API_KEY", "DASHSCOPE_API_KEY",
         "SILICONFLOW_API_KEY", "DEEPSEEK_API_KEY")
    take("embed_dim", "BRAG_EMBED_DIM")
    take("embed_batch_size", "BRAG_EMBED_BATCH_SIZE")
    take("embed_device", "BRAG_EMBED_DEVICE")
    take("embed_normalize", "BRAG_EMBED_NORMALIZE")
    # llm
    take("llm_provider", "BRAG_LLM_PROVIDER")
    take("llm_model", "BRAG_LLM_MODEL")
    take("llm_base_url", "BRAG_LLM_BASE_URL", "OPENAI_BASE_URL", "DEEPSEEK_BASE_URL")
    take("llm_api_key", "BRAG_LLM_API_KEY", "OPENAI_API_KEY", "DASHSCOPE_API_KEY",
         "SILICONFLOW_API_KEY", "DEEPSEEK_API_KEY")
    take("llm_temperature", "BRAG_LLM_TEMPERATURE")
    take("llm_max_tokens", "BRAG_LLM_MAX_TOKENS")
    take("llm_timeout", "BRAG_LLM_TIMEOUT")
    # retrieval
    take("top_k", "BRAG_TOP_K")
    take("candidate_k", "BRAG_CANDIDATE_K")
    take("alpha", "BRAG_ALPHA")
    take("fusion", "BRAG_FUSION")
    take("rrf_k", "BRAG_RRF_K")
    take("use_bm25", "BRAG_USE_BM25")
    take("use_mmr", "BRAG_USE_MMR")
    take("mmr_lambda", "BRAG_MMR_LAMBDA")
    take("lang_boost", "BRAG_LANG_BOOST")
    take("neighbor_window", "BRAG_NEIGHBOR_WINDOW")
    take("max_context_chars", "BRAG_MAX_CONTEXT_CHARS")
    take("answer_cache_size", "BRAG_ANSWER_CACHE_SIZE")
    take("query_expansion", "BRAG_QUERY_EXPANSION")
    take("expansion_count", "BRAG_EXPANSION_COUNT")
    take("rerank", "BRAG_RERANK")
    take("rerank_candidates", "BRAG_RERANK_CANDIDATES")
    take("min_score", "BRAG_MIN_SCORE")
    take("agentic_retrieval", "BRAG_AGENTIC_RETRIEVAL")
    take("per_entity_k", "BRAG_PER_ENTITY_K")
    take("timeline_mode", "BRAG_TIMELINE_MODE")
    take("entity_discovery", "BRAG_ENTITY_DISCOVERY")
    take("timeline_meeting", "BRAG_TIMELINE_MEETING")
    take("enumeration", "BRAG_ENUMERATION")
    take("enum_scan_limit", "BRAG_ENUM_SCAN_LIMIT")
    take("enum_max_batches", "BRAG_ENUM_MAX_BATCHES")
    # llm extras
    take("grounded_only", "BRAG_GROUNDED_ONLY")
    take("thinking", "BRAG_LLM_THINKING")
    # api / logging
    take("api_host", "BRAG_API_HOST")
    take("api_port", "BRAG_API_PORT")
    take("api_auth", "BRAG_API_AUTH")
    take("api_auth_token", "BRAG_API_TOKEN")
    take("log_level", "BRAG_LOG_LEVEL")
    take("log_colors", "BRAG_LOG_COLORS")
    return values


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
SUPPORTED_EMBED_PROVIDERS = ("hash", "api", "local")
SUPPORTED_LLM_PROVIDERS = ("none", "api")


@dataclass
class Settings:
    """Runtime configuration: YAML < environment < explicit arguments."""

    # ---------------------------------------------------------------- paths
    project_root: Path = PROJECT_ROOT
    input_dir: Path = PROJECT_ROOT / "input"
    data_dir: Path = PROJECT_ROOT / "data"
    chroma_dir: Optional[Path] = None      # defaults to <data_dir>/chroma
    ocr_cache_dir: Optional[Path] = None   # defaults to <data_dir>/ocr_cache

    # ------------------------------------------------------------- indexing
    collection: str = "bilingual_docs"
    vector_backend: str = "auto"    # auto | chroma | local (numpy fallback)
    chunk_size: int = 600           # measured in "bilingual tokens" (~CJK chars)
    chunk_overlap: int = 100
    min_chunk_tokens: int = 30
    max_chunk_chars: int = 2400     # hard cap so a single chunk stays LLM-friendly
    add_context_header: bool = True  # prepend "[《file》 p.3 · heading]" to each chunk
    strip_boilerplate: bool = True   # drop repeated PDF headers/footers
    supported_suffixes: tuple = (".pdf", ".txt", ".md", ".markdown")

    # ------------------------------------------------------------ OCR (scans)
    ocr_mode: str = "auto"           # auto (only pages without text) | always | off
    ocr_backend: str = "auto"        # auto | windows | tesseract
    ocr_dpi: int = 200
    ocr_min_chars: int = 20          # a page below this token count is OCR'd
    ocr_lang: str = "zh-Hans-CN"     # Windows OCR language tag
    tesseract_cmd: Optional[str] = None   # path to tesseract.exe (tesseract backend)

    # ------------------------------------------------------------ embeddings
    embed_provider: str = "hash"    # hash | api | local
    embed_model: str = "text-embedding-3-small"
    embed_base_url: Optional[str] = None
    embed_api_key: Optional[str] = None
    embed_dim: int = 1024            # only used by the offline "hash" provider
    embed_batch_size: int = 64
    embed_device: str = "cpu"        # local provider only
    embed_normalize: bool = True

    # ------------------------------------------------------------------- llm
    llm_provider: str = "none"       # none (extractive) | api (OpenAI compatible)
    llm_model: str = "gpt-4o-mini"
    llm_base_url: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_timeout: float = 120.0
    grounded_only: bool = True       # refuse instead of answering from model memory
    thinking: str = "auto"           # auto (fast) | on | off — DeepSeek reasoning mode

    # ------------------------------------------------------------- retrieval
    top_k: int = 5
    candidate_k: int = 30
    alpha: float = 0.6               # weight of the vector branch in weighted fusion
    fusion: str = "rrf"              # rrf | weighted
    rrf_k: int = 60
    use_bm25: bool = True
    use_mmr: bool = True
    mmr_lambda: float = 0.7
    lang_boost: float = 0.15         # prefer chunks in the query language
    neighbor_window: int = 1         # expand hits with adjacent chunks for context
    max_context_chars: int = 7000
    answer_cache_size: int = 128
    # retrieval quality
    query_expansion: bool = True     # LLM rewrites the question into sub-queries
    expansion_count: int = 6         # how many sub-queries to generate (1-10)
    rerank: str = "auto"             # auto | llm | none
    rerank_candidates: int = 20      # candidates fed to the reranker
    min_score: float = 0.0           # below this fused score the answer is refused
    # deep retrieval for aggregation questions ("list/order/compare every X")
    agentic_retrieval: str = "auto"  # auto | on | off
    per_entity_k: int = 2            # evidence passages kept per sub-query
    timeline_mode: str = "auto"      # auto | on | off — chapter/first-appearance timeline
    entity_discovery: str = "auto"   # auto (planner gave too few) | on | off
    timeline_meeting: str = "introduced"  # mention | introduced (正式相识口径)
    enumeration: str = "auto"        # auto | on | off — "有哪些招式/名单" 全量扫描
    enum_scan_limit: int = 200       # 最多扫描多少个提到该词的片段
    enum_max_batches: int = 12       # 抽取批次上限（每批 6 段）

    # ------------------------------------------------------------------ api
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_auth: str = "auto"           # auto | on | off — token check for /api/*
    api_auth_token: str = ""         # empty token = auth disabled
    log_level: str = "INFO"
    log_colors: bool = False         # ANSI colours; off by default (legacy consoles)

    # ------------------------------------------------------------  derived
    extra: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ init
    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root)
        self.input_dir = Path(self.input_dir)
        self.data_dir = Path(self.data_dir)
        self.chroma_dir = Path(self.chroma_dir) if self.chroma_dir else self.data_dir / "chroma"
        self.ocr_cache_dir = Path(self.ocr_cache_dir) if self.ocr_cache_dir else self.data_dir / "ocr_cache"
        self.embed_provider = str(self.embed_provider).lower().strip()
        self.llm_provider = str(self.llm_provider).lower().strip()
        self.fusion = str(self.fusion).lower().strip()
        self.vector_backend = (self.vector_backend or "auto").lower().strip()
        self.ocr_mode = (self.ocr_mode or "auto").lower().strip()
        self.ocr_backend = (self.ocr_backend or "auto").lower().strip()
        # YAML 1.1 parses unquoted on/off as booleans; accept both spellings.
        if isinstance(self.api_auth, bool):
            self.api_auth = "on" if self.api_auth else "off"
        else:
            self.api_auth = str(self.api_auth or "auto").lower().strip()
        self.api_auth_token = str(self.api_auth_token or "").strip()
        self._validate()

    def _validate(self) -> None:
        if self.vector_backend not in ("auto", "chroma", "local"):
            raise ValueError(
                "vector backend (collection.backend / BRAG_VECTOR_BACKEND) must be one of "
                f"('auto', 'chroma', 'local'), got {self.vector_backend!r}"
            )
        if self.ocr_mode not in ("auto", "always", "off"):
            raise ValueError("OCR mode must be one of ('auto', 'always', 'off')")
        if self.ocr_backend not in ("auto", "windows", "tesseract"):
            raise ValueError("OCR backend must be one of ('auto', 'windows', 'tesseract')")
        if self.embed_provider not in SUPPORTED_EMBED_PROVIDERS:
            raise ValueError(
                "embedding provider must be one of "
                f"{SUPPORTED_EMBED_PROVIDERS}, got {self.embed_provider!r}"
            )
        if self.llm_provider not in SUPPORTED_LLM_PROVIDERS:
            raise ValueError(
                "LLM provider must be one of "
                f"{SUPPORTED_LLM_PROVIDERS}, got {self.llm_provider!r}"
            )
        if self.fusion not in ("rrf", "weighted"):
            raise ValueError("retrieval.fusion must be 'rrf' or 'weighted'")
        if self.rerank not in ("auto", "llm", "none"):
            raise ValueError("retrieval.rerank must be 'auto', 'llm' or 'none'")
        if not 1 <= self.expansion_count <= 10:
            raise ValueError("retrieval.expansion_count must be within 1..10")
        if self.thinking not in ("auto", "on", "off"):
            raise ValueError("llm.thinking must be 'auto', 'on' or 'off'")
        if self.agentic_retrieval not in ("auto", "on", "off"):
            raise ValueError("retrieval.agentic_retrieval must be 'auto', 'on' or 'off'")
        if self.per_entity_k < 1:
            raise ValueError("retrieval.per_entity_k must be >= 1")
        if self.timeline_mode not in ("auto", "on", "off"):
            raise ValueError("retrieval.timeline_mode must be 'auto', 'on' or 'off'")
        if self.entity_discovery not in ("auto", "on", "off"):
            raise ValueError("retrieval.entity_discovery must be 'auto', 'on' or 'off'")
        if self.timeline_meeting not in ("mention", "introduced"):
            raise ValueError("retrieval.timeline_meeting must be 'mention' or 'introduced'")
        if self.enumeration not in ("auto", "on", "off"):
            raise ValueError("retrieval.enumeration must be 'auto', 'on' or 'off'")
        if self.enum_scan_limit < 10:
            raise ValueError("retrieval.enum_scan_limit must be >= 10")
        if self.enum_max_batches < 1:
            raise ValueError("retrieval.enum_max_batches must be >= 1")
        if self.api_auth not in ("auto", "on", "off"):
            raise ValueError("api.auth must be 'auto', 'on' or 'off'")
        if self.api_auth == "on" and not self.api_auth_token.strip():
            raise ValueError(
                "api.auth is 'on' but api.auth_token is empty; set a token "
                "(api.auth_token in rag_config.yaml or BRAG_API_TOKEN)"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be within [0, 1]")
        if not 0.0 <= self.mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be within [0, 1]")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")

    # --------------------------------------------------------------- builders
    @property
    def auth_enabled(self) -> bool:
        """Whether /api/* requires the access token."""
        mode = (self.api_auth or "auto").lower()
        if mode == "off":
            return False
        if mode == "on":
            return True
        return bool(self.api_auth_token.strip())

    @classmethod
    def from_env(
        cls,
        config: Optional[Path] = None,
        **overrides: Any,
    ) -> "Settings":
        """Build settings from ``rag_config.yaml``, ``.env`` and explicit overrides."""
        _load_dotenv_once()

        warnings: List[str] = []
        config_path = resolve_config_path(config)
        config_values = load_config_file(config_path, warnings)
        env_values = _env_field_values()

        merged: Dict[str, Any] = {}
        merged.update(config_values)
        merged.update(env_values)
        merged.update(overrides)

        explicit_fields = set(config_values) | set(env_values) | set(overrides)
        if "embed_provider" not in explicit_fields:
            merged["embed_provider"] = "api" if merged.get("embed_api_key") else "hash"
        if "llm_provider" not in explicit_fields:
            merged["llm_provider"] = "api" if merged.get("llm_api_key") else "none"

        settings = cls(**merged)
        # runtime metadata (not dataclass fields, so they never leak into asdict)
        settings.config_path = config_path if (config_path and config_path.exists()) else None
        settings.config_warnings = warnings
        settings.config_sources = {
            "file": sorted(config_values),
            "env": sorted(env_values),
            "explicit": sorted(overrides),
        }
        settings.ensure_dirs()
        return settings

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.chroma_dir, self.ocr_cache_dir):
            Path(path).mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------- utils
    @property
    def embedding_space(self) -> str:
        """Identifier persisted with the collection, guards against model swaps."""
        if self.embed_provider == "hash":
            return f"hash:{self.embed_dim}"
        return f"{self.embed_provider}:{self.embed_model}"

    @property
    def config_file(self) -> Optional[Path]:
        return getattr(self, "config_path", None)

    @property
    def config_warnings_list(self) -> List[str]:
        return list(getattr(self, "config_warnings", []) or [])

    def resolved_llm_ready(self) -> bool:
        return self.llm_provider == "api" and bool(self.llm_api_key)

    def to_dict(self, mask_secrets: bool = True) -> Dict[str, Any]:
        data = asdict(self)
        for key in list(data):
            if isinstance(data[key], Path):
                data[key] = str(data[key])
        if mask_secrets:
            for key in ("embed_api_key", "llm_api_key"):
                if data.get(key):
                    data[key] = "***" + str(data[key])[-4:]
        data.pop("extra", None)
        config_file = self.config_file
        data["config_file"] = str(config_file) if config_file else None
        return data

    def replace(self, **changes: Any) -> "Settings":
        """Return a validated copy with ``changes`` applied."""
        current = {f.name: getattr(self, f.name) for f in fields(self)}
        current.update(changes)
        settings = Settings(**current)
        settings.config_path = self.config_file
        settings.config_warnings = list(self.config_warnings_list)
        return settings

    def describe(self) -> str:
        """Human readable summary used by ``python -m bilingual_rag.cli check``."""
        config_file = self.config_file
        lines = [
            "bilingual_rag configuration",
            f"  config file    : {config_file if config_file else '(none, defaults + env)'}",
            f"  input_dir      : {self.input_dir}",
            f"  data_dir       : {self.data_dir}",
            f"  collection     : {self.collection} (backend={self.vector_backend})",
            f"  chunking       : size={self.chunk_size} overlap={self.chunk_overlap} "
            f"header={self.add_context_header}",
            f"  ocr            : mode={self.ocr_mode} backend={self.ocr_backend} "
            f"dpi={self.ocr_dpi}",
            f"  embeddings     : {self.embedding_space}",
            f"  llm            : {self.llm_provider}"
            + (f" ({self.llm_model})" if self.llm_provider == "api" else " (extractive fallback)"),
            f"  api            : http://{self.api_host}:{self.api_port} "
            + ("auth=on" if self.auth_enabled else "auth=off"),
            f"  retrieval      : top_k={self.top_k} candidates={self.candidate_k} "
            f"fusion={self.fusion} bm25={self.use_bm25} mmr={self.use_mmr}",
            f"  quality        : expansion={self.query_expansion}({self.expansion_count}) "
            f"rerank={self.rerank} agentic={self.agentic_retrieval} "
            f"timeline={self.timeline_mode}/{self.timeline_meeting} "
            f"enum={self.enumeration} grounded_only={self.grounded_only} "
            f"thinking={self.thinking}",
        ]
        warnings = self.config_warnings_list
        if warnings:
            lines.append("  config warnings:")
            lines.extend(f"    - {warning}" for warning in warnings)
        return "\n".join(lines)
