"""Local embedding index and semantic-search tools."""

from .vector_index import RetrievalError, SearchResult, build_index, search

__all__ = ["RetrievalError", "SearchResult", "build_index", "search"]
