#!/usr/bin/env python3
"""Generate answers for the evaluation bank for later manual review."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sec_rag.generation import AnswerError, answer_question  # noqa: E402


DEFAULT_QUESTION_BANK = PROJECT_ROOT / "evals" / "question_bank.json"
DEFAULT_JSON_OUTPUT = PROJECT_ROOT / "evals" / "results" / "answer_outputs.json"
DEFAULT_MARKDOWN_OUTPUT = PROJECT_ROOT / "evals" / "results" / "answer_outputs.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full RAG pipeline for manual answer review."
    )
    parser.add_argument("--question-bank", type=Path, default=DEFAULT_QUESTION_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument(
        "--id",
        action="append",
        dest="ids",
        help="Run only this question ID; repeat for more. Use with --output and --markdown.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0,
        help="Seconds to wait between questions, to stay under hosted rate limits.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Discard an existing checkpoint instead of resuming it.",
    )
    return parser.parse_args()


def _load_questions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = payload.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Question bank must contain a non-empty questions array.")
    return questions


def _load_checkpoint(path: Path, fresh: bool) -> list[dict[str, Any]]:
    if fresh or not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    outputs = payload.get("outputs", [])
    return outputs if isinstance(outputs, list) else []


def _source_payload(source: Any) -> dict[str, Any]:
    return {
        "rank": source.rank,
        "ticker": source.ticker,
        "report_year": source.report_year,
        "item": source.item,
        "section_title": source.section_title,
        "chunk_id": source.chunk_id,
        "score": source.score,
        "filing_url": source.filing_url,
        "text": source.text,
    }


def _render_markdown(outputs: list[dict[str, Any]]) -> str:
    lines = [
        "# Full RAG Answer Outputs",
        "",
        "Manual review report. Check each answer for correctness and whether every citation supports the associated claim.",
        "",
    ]
    for position, output in enumerate(outputs, start=1):
        lines.extend(
            [
                f"## {position}. {output['id']}",
                "",
                f"**Question:** {output['question']}",
                "",
                f"**Category:** {output['category']} · **Difficulty:** {output['difficulty']} · **Mode:** {output['mode']} · **Latency:** {output['elapsed_seconds']:.1f}s",
                "",
                "**Answer:**",
                "",
                output["answer"],
                "",
                "**Manual review:** Correct: ☐ Yes ☐ No · Citations supported: ☐ Yes ☐ No",
                "",
                "**Notes:**",
                "",
            ]
        )
        if output["sources"]:
            lines.extend(["**Cited sources:**", ""])
            for source in output["sources"]:
                lines.extend(
                    [
                        f"- [{source['rank']}] `{source['chunk_id']}` — [SEC filing]({source['filing_url']})",
                        f"  - {source['text']}",
                    ]
                )
        else:
            lines.append("**Cited sources:** None")
        lines.extend(["", "---", ""])
    return "\n".join(lines)


def _save(
    output_path: Path,
    markdown_path: Path,
    outputs: list[dict[str, Any]],
    total_questions: int,
    top_k: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "question_count": total_questions,
        "completed_count": len(outputs),
        "top_k": top_k,
        "outputs": outputs,
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(_render_markdown(outputs).rstrip() + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.top_k <= 0 or args.max_new_tokens <= 0:
        print("Error: top-k and max-new-tokens must be positive.", file=sys.stderr)
        return 1

    try:
        questions = _load_questions(args.question_bank.resolve())
        if args.ids:
            questions = [q for q in questions if q["id"] in args.ids]
        outputs = _load_checkpoint(args.output.resolve(), args.fresh)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    completed_ids = {str(output.get("id")) for output in outputs}
    pending = [question for question in questions if str(question["id"]) not in completed_ids]
    print(f"Completed: {len(outputs)}/{len(questions)} · Pending: {len(pending)}", flush=True)

    for index, question in enumerate(pending):
        if index and args.delay > 0:
            time.sleep(args.delay)
        position = next(
            number for number, value in enumerate(questions, start=1)
            if value["id"] == question["id"]
        )
        print(f"[{position}/{len(questions)}] {question['id']}: {question['question']}", flush=True)
        started = time.perf_counter()
        try:
            result = answer_question(
                str(question["question"]),
                tickers=[str(value) for value in question["tickers"]],
                year=question.get("report_year"),
                item=question.get("item"),
                top_k=args.top_k,
                max_new_tokens=args.max_new_tokens,
            )
            cited_ranks = {
                int(value) for value in re.findall(r"\[(\d+)\]", result.answer)
            }
            cited_sources = [
                _source_payload(source)
                for source in result.sources
                if source.rank in cited_ranks
            ]
            record = {
                "id": question["id"],
                "question": question["question"],
                "tickers": question["tickers"],
                "report_year": question.get("report_year"),
                "item": question.get("item"),
                "category": question["category"],
                "difficulty": question["difficulty"],
                "gold_chunk_ids": question["gold_chunk_ids"],
                "mode": result.mode,
                "model": result.model,
                "verified": result.verified,
                "answer": result.answer,
                "sources": cited_sources,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "error": None,
            }
        except AnswerError as exc:
            record = {
                "id": question["id"],
                "question": question["question"],
                "tickers": question["tickers"],
                "report_year": question.get("report_year"),
                "item": question.get("item"),
                "category": question["category"],
                "difficulty": question["difficulty"],
                "gold_chunk_ids": question["gold_chunk_ids"],
                "mode": "error",
                "answer": f"ERROR: {exc}",
                "sources": [],
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "error": str(exc),
            }
        outputs.append(record)
        _save(args.output.resolve(), args.markdown.resolve(), outputs, len(questions), args.top_k)
        print(
            f"  -> {record['mode']} in {record['elapsed_seconds']:.1f}s; "
            f"{len(record['sources'])} cited source(s)",
            flush=True,
        )

    print(f"Saved JSON: {args.output.resolve()}")
    print(f"Saved review report: {args.markdown.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
