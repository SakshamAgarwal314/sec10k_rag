#!/usr/bin/env python3
"""Ask a grounded question about locally indexed SEC 10-K filings."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sec_rag.generation import AnswerError, answer_question  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer a question from local SEC 10-K passages."
    )
    parser.add_argument("question", help="Natural-language question")
    parser.add_argument(
        "--ticker",
        action="append",
        dest="tickers",
        help="Ticker filter; repeat for multiple companies",
    )
    parser.add_argument("--year", type=int, help="Report-year filter")
    parser.add_argument("--item", help="10-K Item filter, for example 1A or 7")
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of source passages supplied to the model (default: 4)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=300,
        help="Maximum generated answer length in model tokens (default: 300)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = answer_question(
            args.question,
            tickers=args.tickers,
            year=args.year,
            item=args.item,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
        )
    except AnswerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    labels = {
        "generated": "Generated answer",
        "extractive": "Extracted evidence",
        "insufficient": "More data needed",
    }
    label = labels.get(result.mode, "Answer")
    print(f"{label} ({result.model}):" if result.model else f"{label}:")
    print(result.answer)
    if not result.sources:
        return 0
    print("\nSources:")
    cited_numbers = {
        int(value) for value in re.findall(r"\[(\d+)\]", result.answer)
    }
    for number, source in enumerate(result.sources, start=1):
        if number not in cited_numbers:
            continue
        print(
            f"[{number}] {source.ticker} {source.report_year} — Item "
            f"{source.item}: {source.section_title}"
        )
        print(f"    Chunk: {source.chunk_id}")
        print(f"    {source.filing_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
