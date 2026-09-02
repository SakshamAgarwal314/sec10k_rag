#!/usr/bin/env python3
"""Command-line entry point for downloading an SEC 10-K."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sec_rag.ingestion.sec_downloader import SecIngestionError, download_10k  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the latest SEC 10-K for a ticker.")
    parser.add_argument("ticker", help="Stock ticker, for example AMZN or MSFT")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even when the filing is already cached",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        download_10k(args.ticker, force=args.force)
    except SecIngestionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

