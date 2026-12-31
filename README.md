# SEC 10-K Financial Research RAG

[![Tests](https://github.com/SakshamAgarwal314/sec10k_rag/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/SakshamAgarwal314/sec10k_rag/actions/workflows/tests.yml)

A RAG system for SEC 10-K filings, built because financial documents are a pain
to dig through and I want to reduce that friction.

**Status:** in active development. It covers Amazon and Microsoft.

## Current status

The project resolves a stock ticker to an SEC
CIK, downloads and parses the latest 10-K, creates retrieval-ready chunks,
searches them, and generates cited answers with a free hosted model or a local one.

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

To use the stronger hosted answer model, also add a free key from
[console.groq.com](https://console.groq.com):

```text
GROQ_API_KEY="your_key"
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

## Parse a downloaded filing

Parsing uses only local files downloaded during Phase 1; it does not make SEC
network requests. By default, the newest locally available report year is used:

```bash
python scripts/parse_10k.py AMZN
python scripts/parse_10k.py MSFT
```

Select a specific report year or replace cached parsed output with:

```bash
python scripts/parse_10k.py AMZN --year 2025
python scripts/parse_10k.py AMZN --year 2025 --force
```

The parser extracts Item 1 (Business), Item 1A (Risk Factors), and Item 7
(Management's Discussion and Analysis). Results are saved to
`data/processed/<TICKER>/<REPORT_YEAR>/sections.json` with the source filing
metadata needed for later retrieval and citations.

## Chunk parsed sections

Chunking is entirely local and keeps text within its original 10-K section. The
default strategy targets 300 words per chunk with 50 words of overlap and prefers
to end chunks at paragraph boundaries:

```bash
python scripts/chunk_10k.py AMZN
python scripts/chunk_10k.py MSFT
```

Select a report year, change the chunk settings, or replace matching cached
output with:

```bash
python scripts/chunk_10k.py AMZN --year 2025
python scripts/chunk_10k.py AMZN --chunk-size 300 --overlap 50 --force
```

Results are saved to `data/chunks/<TICKER>/<REPORT_YEAR>/chunks.json`. Every
chunk has a deterministic ID plus its ticker, report year, section, and source
filing URL for later retrieval and citation work.

## Build a local search index

Embeddings use the MIT-licensed `BAAI/bge-small-en-v1.5` model through Sentence
Transformers. No OpenAI key or paid embedding API is needed. The first run
downloads the model from Hugging Face; later runs use the locally cached copy.

If you created chunks using the old 500-word default, regenerate them first so
they fit the model's 512-token input limit:

```bash
python scripts/chunk_10k.py AMZN --force
python scripts/chunk_10k.py MSFT --force
```

Then build an index for each filing:

```bash
python scripts/build_index.py AMZN
python scripts/build_index.py MSFT
```

Indexes are saved beneath `data/indexes/<TICKER>/<REPORT_YEAR>/` and ignored by
Git. A compatible existing index is reused unless `--force` is supplied.

## Search the filings

Search one company:

```bash
python scripts/search_10k.py "What AI-related risks does Amazon discuss?" --ticker AMZN
```

Search multiple companies or restrict results to a filing section:

```bash
python scripts/search_10k.py "What competitive risks are discussed?" --ticker AMZN --ticker MSFT
python scripts/search_10k.py "What could disrupt operations?" --ticker AMZN --item 1A --top-k 3
```

Search combines embedding similarity with BM25 keyword matching, so it finds both
related wording and exact terms.

The command returns ranked source passages with their chunk IDs and original SEC
filing URLs.

## Ask a grounded question

With `GROQ_API_KEY` set, answers come from `openai/gpt-oss-120b` on Groq, and your
question and the retrieved passages are sent to Groq. Without a key, or if Groq is
unavailable or rate limited, the local `Qwen/Qwen2.5-1.5B-Instruct` model is used
and nothing leaves your machine. Its first use downloads it from Hugging Face.

```bash
python scripts/ask_10k.py "What cybersecurity risks does Microsoft disclose?" \
  --ticker MSFT --item 1A
```

You can repeat `--ticker` for a cross-company question or use `--year`, `--item`,
`--top-k`, and `--max-new-tokens` to control retrieval and generation. Answers
are restricted to the retrieved passages and use bracketed citations that map to
the SEC sources printed below the answer. Every sentence is checked against the
passages it cites for wording, figures, names, and the right company. A rejected
Groq answer is retried once; if no answer passes, the command quotes the filing.
These checks reduce unsupported claims but do not catch all of them. Questions about
companies that are not indexed are declined.

Set `GROQ_DOUBLE_CHECK=1` in `.env` to have Groq compare each sentence with its cited
passage and remove the ones it does not support. This is off by default: it did not
clearly improve any grade in testing, and it doubles the requests. A question uses one
or two Groq requests without it and two to four with it.

## Run the tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests need no API key, model download, or network. GitHub Actions runs both
commands on every push.

## Evaluate retrieval

The repository includes a 50-question bank with manually selected gold chunks
for Amazon, Microsoft, and cross-company searches. Run the baseline evaluation:

```bash
python scripts/evaluate_retrieval.py
```

The report includes Hit@5, macro and micro Recall@5, mean reciprocal rank, and
cross-company coverage. Detailed per-question rankings are saved beneath
`evals/results/` for error analysis.

## Results

| Measure | Result |
|---|---|
| Search, 50 questions | 96% Hit@5, 0.738 MRR |
| Answers, 25 questions | 16 correct, 8 partly correct, 1 failed |

An AI model (Claude) graded the answers against the filing passages; no person has
reviewed the grades. They were measured with the double-check on and before a later fix
to the figure check, and a few of the questions were seen during development. Business
questions did best (6 of 6 correct) and company comparisons worst (2 of 5). Every grade
and reason is in
[groq_answers_final_25_grades.md](evals/results/groq_answers_final_25_grades.md).

## Run the local web interface

Start the FastAPI backend and responsive research interface:

```bash
python scripts/run_web.py
```

Open `http://127.0.0.1:8000` in a browser. Enter submits a question and
Shift+Enter adds a new line. The interface presents a grounded answer followed
by expandable citations, with ticker and section filters and links to the
original SEC filings. Search runs locally; answers use Groq when a key is set.

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.
