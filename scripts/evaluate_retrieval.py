#!/usr/bin/env python3
"""Evaluate local 10-K retrieval against a labeled question bank."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sec_rag.retrieval import RetrievalError, search  # noqa: E402
from sec_rag.retrieval.embeddings import DEFAULT_MODEL  # noqa: E402


DEFAULT_QUESTION_BANK = PROJECT_ROOT / "evals" / "question_bank.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evals" / "results" / "retrieval_baseline.json"


class EvaluationError(RuntimeError):
    """Raised when the evaluation bank or retrieval run is invalid."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate semantic retrieval against labeled gold chunks."
    )
    parser.add_argument(
        "--question-bank",
        type=Path,
        default=DEFAULT_QUESTION_BANK,
        help="Question-bank JSON path",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved chunks to evaluate (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for detailed JSON results",
    )
    return parser.parse_args()


def _load_question_bank(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvaluationError(f"Question bank not found: {path}") from exc
    except OSError as exc:
        raise EvaluationError(f"Could not read question bank {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"Question bank contains malformed JSON: {path}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("questions"), list):
        raise EvaluationError("Question bank must contain a questions array.")
    questions = payload["questions"]
    if not questions:
        raise EvaluationError("Question bank contains no questions.")

    required = {
        "id",
        "question",
        "tickers",
        "report_year",
        "item",
        "category",
        "difficulty",
        "gold_chunk_ids",
    }
    seen_ids: set[str] = set()
    for position, question in enumerate(questions):
        if not isinstance(question, dict):
            raise EvaluationError(f"Question {position} is not an object.")
        missing = sorted(required.difference(question))
        if missing:
            raise EvaluationError(
                f"Question {position} is missing fields: {', '.join(missing)}."
            )
        question_id = str(question["id"])
        if question_id in seen_ids:
            raise EvaluationError(f"Duplicate question ID: {question_id}.")
        seen_ids.add(question_id)
        if not str(question["question"]).strip():
            raise EvaluationError(f"Question {question_id} has empty text.")
        if not isinstance(question["tickers"], list) or not question["tickers"]:
            raise EvaluationError(f"Question {question_id} has no ticker filters.")
        if not isinstance(question["gold_chunk_ids"], list) or not question[
            "gold_chunk_ids"
        ]:
            raise EvaluationError(f"Question {question_id} has no gold chunks.")

    return payload, questions


def _ticker_from_chunk_id(chunk_id: str) -> str:
    return chunk_id.split("-", 1)[0].upper()


def _evaluate_question(
    question: dict[str, Any], top_k: int
) -> dict[str, Any]:
    try:
        results = search(
            str(question["question"]),
            tickers=[str(value) for value in question["tickers"]],
            year=question["report_year"],
            item=question["item"],
            top_k=top_k,
        )
    except RetrievalError as exc:
        raise EvaluationError(f"{question['id']}: {exc}") from exc

    retrieved_ids = [result.chunk_id for result in results]
    gold_ids = [str(value) for value in question["gold_chunk_ids"]]
    gold_set = set(gold_ids)
    hits = [chunk_id for chunk_id in retrieved_ids if chunk_id in gold_set]
    first_gold_rank = next(
        (rank for rank, chunk_id in enumerate(retrieved_ids, start=1) if chunk_id in gold_set),
        None,
    )

    requested_tickers = {str(value).upper() for value in question["tickers"]}
    gold_tickers = {_ticker_from_chunk_id(chunk_id) for chunk_id in gold_ids}
    hit_tickers = {_ticker_from_chunk_id(chunk_id) for chunk_id in hits}
    expected_tickers = requested_tickers.intersection(gold_tickers)
    company_coverage = (
        len(hit_tickers.intersection(expected_tickers)) / len(expected_tickers)
        if expected_tickers
        else 0.0
    )

    return {
        "id": question["id"],
        "question": question["question"],
        "category": question["category"],
        "difficulty": question["difficulty"],
        "tickers": question["tickers"],
        "report_year": question["report_year"],
        "item": question["item"],
        "gold_chunk_ids": gold_ids,
        "retrieved_chunk_ids": retrieved_ids,
        "hit_chunk_ids": hits,
        "hit": bool(hits),
        "recall": len(set(hits)) / len(gold_set),
        "first_gold_rank": first_gold_rank,
        "reciprocal_rank": 1.0 / first_gold_rank if first_gold_rank else 0.0,
        "company_coverage": company_coverage,
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate(question_bank_path: Path, top_k: int) -> dict[str, Any]:
    """Run retrieval for every question and return detailed metrics."""

    if top_k <= 0:
        raise EvaluationError("top-k must be greater than zero.")
    bank, questions = _load_question_bank(question_bank_path)
    details = [_evaluate_question(question, top_k) for question in questions]

    total_gold = sum(len(set(detail["gold_chunk_ids"])) for detail in details)
    total_hits = sum(len(set(detail["hit_chunk_ids"])) for detail in details)
    cross_company = [
        detail for detail in details if len(set(detail["tickers"])) > 1
    ]

    summary = {
        "question_count": len(details),
        "gold_label_count": total_gold,
        f"hit_at_{top_k}": _mean([float(detail["hit"]) for detail in details]),
        f"macro_recall_at_{top_k}": _mean(
            [float(detail["recall"]) for detail in details]
        ),
        f"micro_recall_at_{top_k}": total_hits / total_gold if total_gold else 0.0,
        "mrr": _mean([float(detail["reciprocal_rank"]) for detail in details]),
        f"cross_company_coverage_at_{top_k}": _mean(
            [float(detail["company_coverage"]) for detail in cross_company]
        ),
        "questions_by_category": dict(Counter(detail["category"] for detail in details)),
        "questions_by_difficulty": dict(
            Counter(detail["difficulty"] for detail in details)
        ),
    }
    return {
        "schema_version": 1,
        "question_bank": bank.get("name", question_bank_path.name),
        "embedding_model": DEFAULT_MODEL,
        "top_k": top_k,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "questions": details,
    }


def _print_summary(results: dict[str, Any]) -> None:
    top_k = results["top_k"]
    summary = results["summary"]
    print(f"Questions: {summary['question_count']}")
    print(f"Gold labels: {summary['gold_label_count']}")
    print(f"Hit@{top_k}: {summary[f'hit_at_{top_k}']:.1%}")
    print(f"Macro Recall@{top_k}: {summary[f'macro_recall_at_{top_k}']:.1%}")
    print(f"Micro Recall@{top_k}: {summary[f'micro_recall_at_{top_k}']:.1%}")
    print(f"MRR: {summary['mrr']:.3f}")
    print(
        f"Cross-company coverage@{top_k}: "
        f"{summary[f'cross_company_coverage_at_{top_k}']:.1%}"
    )


def main() -> int:
    args = parse_args()
    question_bank_path = args.question_bank.resolve()
    output_path = args.output.resolve()
    try:
        results = evaluate(question_bank_path, args.top_k)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    except (EvaluationError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_summary(results)
    try:
        rendered_path = output_path.relative_to(PROJECT_ROOT)
    except ValueError:
        rendered_path = output_path
    print(f"Saved: {rendered_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
