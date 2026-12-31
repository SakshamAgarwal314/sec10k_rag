"""Run small made-up filings through parse, chunk, index and search."""

import json
import re
import zlib

import numpy as np
import pytest

from sec_rag.chunking import ChunkingError, text_chunker
from sec_rag.parsing import filing_parser
from sec_rag.retrieval import RetrievalError, vector_index
from sec_rag.retrieval.keywords import bm25_scores

SECTIONS = [
    ("Item 1. Business", "We sell cloud software and devices to customers. "),
    ("Item 1A. Risk Factors", "Cyberattacks and outages could disrupt operations. "),
    ("Item 1B. Unresolved Staff Comments", "None. "),
    (
        "Item 7. Management’s Discussion and Analysis of Financial Condition "
        "and Results of Operations",
        "Revenue increased because of higher subscription sales. ",
    ),
    ("Item 7A. Quantitative and Qualitative Disclosures About Market Risk", "None. "),
]


def fake_embed(texts):
    """Give texts that share words similar vectors, without a real model."""

    vectors = np.zeros((len(texts), vector_index.EMBEDDING_DIMENSIONS), np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            vectors[row, zlib.crc32(word.encode()) % vectors.shape[1]] += 1
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def data(tmp_path, monkeypatch):
    roots = {name: tmp_path / name for name in ("raw", "processed", "chunks", "indexes")}
    monkeypatch.setattr(filing_parser, "RAW_DATA_ROOT", roots["raw"])
    monkeypatch.setattr(filing_parser, "PROCESSED_DATA_ROOT", roots["processed"])
    monkeypatch.setattr(text_chunker, "PROCESSED_DATA_ROOT", roots["processed"])
    monkeypatch.setattr(text_chunker, "CHUNK_DATA_ROOT", roots["chunks"])
    monkeypatch.setattr(vector_index, "CHUNK_DATA_ROOT", roots["chunks"])
    monkeypatch.setattr(vector_index, "INDEX_DATA_ROOT", roots["indexes"])
    monkeypatch.setattr(vector_index, "load_model", lambda: None)
    monkeypatch.setattr(vector_index, "embed_passages", lambda _, t: fake_embed(t))
    monkeypatch.setattr(vector_index, "embed_query", lambda _, q: fake_embed([q])[0])
    return roots


def write_filing(roots, ticker, sections=SECTIONS):
    folder = roots["raw"] / ticker / "2025"
    folder.mkdir(parents=True)
    contents = "".join(f"<p>{heading}</p><p>12</p>" for heading, _ in sections)
    body = "".join(
        f"<h2>{heading}</h2>" + f"<p>{text * 15}</p>" * 6 for heading, text in sections
    )
    (folder / "10k.html").write_text(
        f"<html><body><p>Table of Contents</p>{contents}{body}"
        '<div style="display: none">hidden secret</div></body></html>',
        encoding="utf-8",
    )
    metadata = {
        "cik": 1,
        "ticker": ticker,
        "company_name": f"{ticker} CORP",
        "form": "10-K",
        "filing_date": "2026-01-31",
        "report_date": "2025-12-31",
        "accession_number": "1-1",
        "filing_url": f"https://example.com/{ticker}",
    }
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def build(roots, *tickers):
    for ticker in tickers:
        write_filing(roots, ticker)
        filing_parser.parse_10k(ticker)
        text_chunker.chunk_10k(ticker)
        vector_index.build_index(ticker)


def test_parser_splits_sections_and_skips_the_table_of_contents(data):
    write_filing(data, "AAA")
    payload = json.loads(filing_parser.parse_10k("aaa").read_text(encoding="utf-8"))
    text = {section["item"]: section["text"] for section in payload["sections"]}
    assert list(text) == ["1", "1A", "7"]
    assert text["1"].startswith("We sell cloud") and "Cyberattacks" not in text["1"]
    assert text["1A"].startswith("Cyberattacks") and "Revenue" not in text["1A"]
    assert text["7"].startswith("Revenue") and "secret" not in text["7"]


def test_parser_reports_a_missing_section(data):
    write_filing(data, "AAA", SECTIONS[:3])
    with pytest.raises(filing_parser.SecParsingError, match="Item 7"):
        filing_parser.parse_10k("AAA")


def test_chunks_overlap_and_stay_in_their_section(data):
    write_filing(data, "AAA")
    filing_parser.parse_10k("AAA")
    path = text_chunker.chunk_10k("AAA")
    chunks = json.loads(path.read_text(encoding="utf-8"))["chunks"]
    assert len({chunk["chunk_id"] for chunk in chunks}) == len(chunks)
    assert max(chunk["word_count"] for chunk in chunks) <= 300
    risk = [chunk["text"] for chunk in chunks if chunk["item"] == "1A"]
    assert len(risk) > 1
    assert risk[0].split()[-50:] == risk[1].split()[:50]
    assert not any("cloud" in text or "Revenue" in text for text in risk)


def test_overlap_must_be_smaller_than_the_chunk(data):
    with pytest.raises(ChunkingError):
        text_chunker.chunk_10k("AAA", chunk_size=50, overlap=50)


def test_search_finds_the_right_section_and_respects_filters(data):
    build(data, "AAA", "BBB")
    top = vector_index.search("cyberattacks and outages disrupt operations")[0]
    assert top.item == "1A" and top.rank == 1
    results = vector_index.search("operations", tickers=["BBB"], item="1a", top_k=10)
    assert {(result.ticker, result.item) for result in results} == {("BBB", "1A")}
    with pytest.raises(RetrievalError, match="ZZZ"):
        vector_index.search("operations", tickers=["ZZZ"])


def test_rebuilding_an_index_does_not_duplicate_chunks(data):
    build(data, "AAA")
    records = data["indexes"] / "AAA" / "2025" / "records.json"
    before = records.read_text(encoding="utf-8")
    vector_index.build_index("AAA")
    vector_index.build_index("AAA", force=True)
    assert records.read_text(encoding="utf-8") == before


def test_exact_words_lift_a_passage_that_meaning_ranks_lower():
    texts = ["operating cash flow was strong", "profits grew", "sales grew"]
    keywords = bm25_scores("operating cash flows", texts)
    assert keywords[0] > 0 and keywords[1:] == [0, 0]
    assert vector_index._fused_order([0.70, 0.71, 0.60], keywords)[0] == 0
