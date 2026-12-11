"""Retrieval / answer evaluation harness.

Runs a JSONL question set against the engine and reports:

* ``hit@k``          – at least one expected source appears in the top-k sources
* ``recall@k``       – share of expected sources that were retrieved
* ``page_hit@k``     – expected page retrieved (when the case declares pages)
* ``MRR``            – mean reciprocal rank of the first correct source/page
* ``keyword_coverage`` – share of expected keywords present in the generated answer
* ``citation_precision`` – share of citations pointing at an expected source

Cross-lingual cases (Chinese question about an English document, or the other way
round) are reported separately: they only work with genuinely multilingual
embeddings, so they should not drag down the headline numbers of a lexical
embedder.

Usage::

    python -m bilingual_rag.cli eval
    python -m bilingual_rag.cli eval --questions eval/questions.jsonl --json data/eval.json
    
8、服务与运维：`brag eval` 检索质量评测（命中率/引用覆盖等）
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from bilingual_rag.logging_utils import get_logger

logger = get_logger("evaluation")


@dataclass
class EvalCase:
    id: str
    question: str
    lang: str = "auto"
    expected_sources: List[str] = field(default_factory=list)
    expected_pages: List[int] = field(default_factory=list)
    expected_keywords: List[str] = field(default_factory=list)
    cross_lingual: bool = False


@dataclass
class CaseResult:
    case: EvalCase
    hit: bool = False
    recall: float = 0.0
    page_hit: Optional[bool] = None
    reciprocal_rank: float = 0.0
    keyword_coverage: Optional[float] = None
    context_coverage: Optional[float] = None
    citation_precision: Optional[float] = None
    answer: str = ""
    mode: str = ""
    retrieved: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.case.id,
            "lang": self.case.lang,
            "question": self.case.question,
            "cross_lingual": self.case.cross_lingual,
            "hit": self.hit,
            "recall": round(self.recall, 3),
            "page_hit": self.page_hit,
            "reciprocal_rank": round(self.reciprocal_rank, 3),
            "keyword_coverage": None if self.keyword_coverage is None else round(self.keyword_coverage, 3),
            "context_coverage": None if self.context_coverage is None else round(self.context_coverage, 3),
            "citation_precision": None if self.citation_precision is None else round(self.citation_precision, 3),
            "mode": self.mode,
            "latency_ms": round(self.latency_ms, 1),
            "retrieved": [
                {"source": hit.get("source"), "page": hit.get("page"), "score": hit.get("score")}
                for hit in self.retrieved
            ],
            "answer": self.answer,
        }


@dataclass
class EvalReport:
    results: List[CaseResult] = field(default_factory=list)
    k: int = 5
    with_answers: bool = True
    elapsed_s: float = 0.0

    # ------------------------------------------------------------- aggregates
    def _subset(self, cross_lingual: bool) -> List[CaseResult]:
        return [r for r in self.results if r.case.cross_lingual is cross_lingual]

    @staticmethod
    def _mean(values: List[Optional[float]]) -> float:
        cleaned = [v for v in values if v is not None]
        return sum(cleaned) / len(cleaned) if cleaned else 0.0

    def metrics(self, cross_lingual: bool = False) -> Dict[str, float]:
        subset = self._subset(cross_lingual)
        if not subset:
            return {}
        return {
            "cases": len(subset),
            "hit_rate": self._mean([1.0 if r.hit else 0.0 for r in subset]),
            "recall": self._mean([r.recall for r in subset]),
            "page_hit_rate": self._mean([
                1.0 if r.page_hit else 0.0 for r in subset if r.page_hit is not None
            ]),
            "mrr": self._mean([r.reciprocal_rank for r in subset]),
            "context_coverage": self._mean([r.context_coverage for r in subset]),
            "keyword_coverage": self._mean([r.keyword_coverage for r in subset]),
            "citation_precision": self._mean([r.citation_precision for r in subset]),
        }

    @property
    def hit_rate(self) -> float:
        return self.metrics(False).get("hit_rate", 0.0)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "k": self.k,
            "with_answers": self.with_answers,
            "elapsed_s": round(self.elapsed_s, 2),
            "main": self.metrics(False),
            "cross_lingual": self.metrics(True),
            "cases": [r.as_dict() for r in self.results],
        }

    # ----------------------------------------------------------------- output
    def print_summary(self) -> None:
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(title=f"RAG evaluation (top_k={self.k}, answers={self.with_answers})")
            for column in ("metric", "main (same-language)", "cross-lingual"):
                table.add_column(column)
            main = self.metrics(False)
            cross = self.metrics(True)
            for key in ("cases", "hit_rate", "recall", "page_hit_rate", "mrr",
                        "context_coverage", "keyword_coverage", "citation_precision"):
                if key not in main and key not in cross:
                    continue
                fmt = (lambda v: f"{v:.3f}") if key not in ("cases",) else (lambda v: f"{int(v)}")
                table.add_row(
                    key,
                    fmt(main[key]) if key in main else "-",
                    fmt(cross[key]) if key in cross else "-",
                )
            console.print(table)

            detail = Table(title="per case")
            for column in ("id", "lang", "hit", "rr", "ctx", "kw", "cit", "mode", "ms"):
                detail.add_column(column, overflow="fold")
            for result in self.results:
                detail.add_row(
                    result.case.id,
                    result.case.lang,
                    "Y" if result.hit else "N",
                    f"{result.reciprocal_rank:.2f}",
                    "-" if result.context_coverage is None else f"{result.context_coverage:.2f}",
                    "-" if result.keyword_coverage is None else f"{result.keyword_coverage:.2f}",
                    "-" if result.citation_precision is None else f"{result.citation_precision:.2f}",
                    result.mode or "-",
                    f"{result.latency_ms:.0f}",
                )
            console.print(detail)
        except Exception:  # pragma: no cover - rich missing
            for result in self.results:
                print(f"{result.case.id}: hit={result.hit} rr={result.reciprocal_rank:.2f}")
            print(self.metrics(False))


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def load_cases(path: Path) -> List[EvalCase]:
    cases: List[EvalCase] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("skipping malformed line %d: %s", line_number, exc)
                continue
            cases.append(
                EvalCase(
                    id=str(payload.get("id", f"case-{line_number}")),
                    question=payload["question"],
                    lang=payload.get("lang", "auto"),
                    expected_sources=list(payload.get("expected_sources", [])),
                    expected_pages=[int(p) for p in payload.get("expected_pages", [])],
                    expected_keywords=list(payload.get("expected_keywords", [])),
                    cross_lingual=bool(payload.get("cross_lingual", False)),
                )
            )
    return cases


def _keyword_coverage(answer: str, keywords: List[str]) -> Optional[float]:
    if not keywords or not answer:
        return None
    lowered = answer.lower()
    hits = sum(1 for keyword in keywords if keyword.lower() in lowered)
    return hits / len(keywords)


def evaluate_case(engine: Any, case: EvalCase, k: int, do_answers: bool) -> CaseResult:
    started = time.perf_counter()
    result = CaseResult(case=case)
    hits = engine.search(case.question, k=k, expand_neighbors=False)
    result.retrieved = [hit.as_dict() for hit in hits]

    expected_sources = {source.lower() for source in case.expected_sources}
    first_correct_rank: Optional[int] = None
    covered_sources: set = set()

    for rank, hit in enumerate(hits, start=1):
        source_match = not expected_sources or hit.source.lower() in expected_sources
        page_match = (not case.expected_pages) or (hit.page in case.expected_pages)
        if source_match:
            covered_sources.add(hit.source.lower())
        if source_match and page_match:
            if first_correct_rank is None:
                first_correct_rank = rank

    result.hit = first_correct_rank is not None
    result.recall = (
        len(covered_sources) / len(expected_sources) if expected_sources
        else (1.0 if result.hit else 0.0)
    )
    if case.expected_pages:
        result.page_hit = any(
            hit.page in case.expected_pages
            and (not expected_sources or hit.source.lower() in expected_sources)
            for hit in hits
        )
    result.reciprocal_rank = 1.0 / first_correct_rank if first_correct_rank else 0.0
    result.context_coverage = _keyword_coverage(
        "\n".join(hit.text for hit in hits), case.expected_keywords
    )

    if do_answers:
        answer = engine.ask(case.question, k=k, use_cache=False)
        result.answer = answer.text
        result.mode = answer.mode
        result.keyword_coverage = _keyword_coverage(answer.text, case.expected_keywords)
        if answer.citations and expected_sources:
            correct = sum(1 for c in answer.citations if c.source.lower() in expected_sources)
            result.citation_precision = correct / len(answer.citations)

    result.latency_ms = (time.perf_counter() - started) * 1000
    return result


def run_evaluation(
    engine: Any,
    questions_path: Path,
    k: int = 5,
    do_answers: bool = True,
) -> EvalReport:
    cases = load_cases(Path(questions_path))
    logger.info("evaluating %d cases with top_k=%d", len(cases), k)
    started = time.perf_counter()
    report = EvalReport(k=k, with_answers=do_answers)
    for case in cases:
        report.results.append(evaluate_case(engine, case, k, do_answers))
    report.elapsed_s = time.perf_counter() - started
    return report
