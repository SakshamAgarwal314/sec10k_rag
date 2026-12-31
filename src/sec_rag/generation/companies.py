"""Work out which companies a question is about."""

from __future__ import annotations

import json
import re

from sec_rag.retrieval import vector_index


# Names people commonly use, including companies that may not be indexed yet.
# A company missing from this list is recognized only once it has been indexed.
KNOWN_COMPANIES = {
    "AAPL": ("Apple",),
    "ADBE": ("Adobe",),
    "AMD": ("AMD",),
    "AMZN": ("Amazon", "AWS"),
    "AVGO": ("Broadcom",),
    "BA": ("Boeing",),
    "BAC": ("Bank of America",),
    "COST": ("Costco",),
    "CRM": ("Salesforce",),
    "CSCO": ("Cisco",),
    "CVX": ("Chevron",),
    "DIS": ("Disney",),
    "GOOGL": ("Alphabet", "Google"),
    "GS": ("Goldman Sachs",),
    "IBM": ("IBM",),
    "INTC": ("Intel",),
    "JNJ": ("Johnson & Johnson",),
    "JPM": ("JPMorgan", "JP Morgan"),
    "KO": ("Coca-Cola", "Coca Cola"),
    "MCD": ("McDonald's",),
    "META": ("Meta", "Facebook"),
    "MSFT": ("Microsoft",),
    "NFLX": ("Netflix",),
    "NKE": ("Nike",),
    "NVDA": ("Nvidia",),
    "ORCL": ("Oracle",),
    "PEP": ("PepsiCo", "Pepsi"),
    "PFE": ("Pfizer",),
    "PG": ("Procter & Gamble",),
    "TSLA": ("Tesla",),
    "TGT": ("Target",),
    "UBER": ("Uber",),
    "V": ("Visa",),
    "WMT": ("Walmart",),
    "XOM": ("Exxon", "ExxonMobil"),
}
# These are also ordinary words, so they only count when capitalized.
AMBIGUOUS_NAMES = {"Intel", "Meta", "Oracle", "Target", "Visa"}


def indexed_companies() -> dict[str, str]:
    """Return the indexed tickers and the company names in their filings."""

    companies: dict[str, str] = {}
    for path in sorted(vector_index.INDEX_DATA_ROOT.glob("*/*/records.json")):
        try:
            first = json.loads(path.read_text(encoding="utf-8"))[0]
            companies[str(first["ticker"])] = str(first["company_name"])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    return companies


def company_names(ticker: str, filing_name: str = "") -> tuple[str, ...]:
    if ticker in KNOWN_COMPANIES:
        return KNOWN_COMPANIES[ticker]
    words = filing_name.split()
    return (words[0].title(),) if words else (ticker,)


def display_name(ticker: str, filing_name: str = "") -> str:
    return company_names(ticker, filing_name)[0]


def mentions(text: str, ticker: str, filing_name: str = "") -> bool:
    for name in company_names(ticker, filing_name):
        flags = 0 if name in AMBIGUOUS_NAMES else re.IGNORECASE
        # The optional "s" accepts possessives typed without an apostrophe.
        if re.search(rf"(?<!\w){re.escape(name)}s?(?!\w)", text, flags):
            return True
    return len(ticker) >= 3 and bool(
        re.search(rf"(?<!\w){re.escape(ticker)}(?!\w)", text)
    )


def companies_in(text: str, indexed: dict[str, str]) -> list[str]:
    """Return every known or indexed ticker named in the text."""

    tickers = dict.fromkeys([*indexed, *KNOWN_COMPANIES])
    return [
        ticker for ticker in tickers if mentions(text, ticker, indexed.get(ticker, ""))
    ]
