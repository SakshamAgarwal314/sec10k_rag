# SEC 10-K Financial Research RAG

A RAG system for SEC 10-K filings, built because financial documents are a pain
to dig through and I want to reduce that friction.

## Current status

Phase 1: SEC ingestion. The project currently resolves a stock ticker to an SEC
CIK, finds the company's latest 10-K, and downloads the filing with its source
metadata.

## Long-term goal

Provide natural-language question answering over financial filings with answers
grounded in, and cited back to, the original SEC documents.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and replace the placeholder with an identifying user agent containing
your name and email address:

```text
SEC_USER_AGENT="Your Name your_email@example.com"
```

The SEC asks automated clients to identify themselves. The local `.env` file is
ignored by Git and should not be committed.

## Run

Download the latest Amazon 10-K:

```bash
python scripts/download_10k.py AMZN
```

Use `--force` to replace a previously downloaded filing:

```bash
python scripts/download_10k.py MSFT --force
```

## Expected result

The filing is saved beneath `data/raw/<TICKER>/<REPORT_YEAR>/10k.html`, with a
neighboring `metadata.json` that records the filing dates, accession number,
primary document, and source URLs. Running the command again checks the SEC for
the latest filing and reuses the local file when it is already cached.
