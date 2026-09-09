# SEC 10-K Financial Research RAG

A RAG system for SEC 10-K filings, built because financial documents are a pain
to dig through and I want to reduce that friction. [CURRENTLY IN PROGRESS AGAIN.. LOST ACCESS TO $100 FABLE 5 CREDITS :< ] 

## Current status

Phase 4: local semantic retrieval. The project resolves a stock ticker to an
SEC CIK, downloads and parses the latest 10-K, creates retrieval-ready chunks,
embeds them locally, and searches them without a paid API.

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

The command returns ranked source passages with their chunk IDs and original SEC
filing URLs. It does not generate a narrative answer yet.
