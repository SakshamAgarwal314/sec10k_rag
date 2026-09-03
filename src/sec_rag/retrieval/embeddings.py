"""Load the local embedding model and create normalized vectors."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np


DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384
MAX_MODEL_TOKENS = 512
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingError(RuntimeError):
    """Raised when the local embedding model cannot create valid vectors."""


@lru_cache(maxsize=2)
def load_model(model_name: str = DEFAULT_MODEL) -> Any:
    """Load a Sentence Transformers model without executing remote model code."""

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "sentence-transformers is not installed. Run pip install -r requirements.txt."
        ) from exc

    try:
        return SentenceTransformer(
            model_name,
            trust_remote_code=False,
            local_files_only=True,
        )
    except Exception:
        pass

    try:
        return SentenceTransformer(model_name, trust_remote_code=False)
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load local embedding model {model_name!r}. The first run "
            "needs internet access to download it; later runs use the local cache. "
            f"Details: {exc}"
        ) from exc


def validate_passage_lengths(model: Any, texts: list[str]) -> None:
    """Reject passages that would be silently truncated by the model."""

    try:
        tokenized = model.tokenizer(
            texts,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        lengths = tokenized["attention_mask"].sum(dim=1).tolist()
    except Exception as exc:
        raise EmbeddingError(f"Could not tokenize chunks: {exc}") from exc

    too_long = [index for index, length in enumerate(lengths) if length > MAX_MODEL_TOKENS]
    if too_long:
        first = too_long[0]
        raise EmbeddingError(
            f"Chunk {first} is {lengths[first]} model tokens, above the "
            f"{MAX_MODEL_TOKENS}-token limit. Re-run chunk_10k.py with the current "
            "300-word default and --force."
        )


def embed_passages(model: Any, texts: list[str]) -> np.ndarray:
    """Embed filing passages as normalized float32 rows."""

    if not texts:
        raise EmbeddingError("No passages were provided for embedding.")
    validate_passage_lengths(model, texts)
    return _encode(model, texts)


def embed_query(model: Any, query: str) -> np.ndarray:
    """Embed one search query with BGE's retrieval instruction."""

    cleaned = query.strip()
    if not cleaned:
        raise EmbeddingError("Search query cannot be empty.")
    matrix = _encode(model, [QUERY_PREFIX + cleaned])
    return matrix[0]


def _encode(model: Any, texts: list[str]) -> np.ndarray:
    try:
        vectors = model.encode(
            texts,
            batch_size=16,
            show_progress_bar=len(texts) > 16,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    except Exception as exc:
        raise EmbeddingError(f"Local embedding failed: {exc}") from exc

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape != (len(texts), EMBEDDING_DIMENSIONS):
        raise EmbeddingError(
            f"Unexpected embedding shape {matrix.shape}; expected "
            f"({len(texts)}, {EMBEDDING_DIMENSIONS})."
        )
    if not np.isfinite(matrix).all():
        raise EmbeddingError("Embedding model returned non-finite values.")

    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise EmbeddingError("Embedding model returned vectors that are not normalized.")
    return matrix
