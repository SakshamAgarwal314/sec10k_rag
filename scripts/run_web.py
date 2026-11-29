#!/usr/bin/env python3
"""Run the local SEC 10-K research web application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local research website.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Reload the server when source files change",
    )
    return parser.parse_args()


def main() -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "Error: web dependencies are missing. Run pip install -r requirements.txt.",
            file=sys.stderr,
        )
        return 1

    args = parse_args()
    uvicorn.run(
        "sec_rag.web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
