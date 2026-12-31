"""Score passages by exact word matches with BM25."""

from __future__ import annotations

import math
import re
from collections import Counter

# Standard BM25 constants: term-repeat saturation and length normalization.
K1 = 1.5
B = 0.75
STOP_WORDS = set(
    """a about an and are as at be by can could did do does for from had has have how
    in into is it its may might of on or our say says than that the their them these
    they this to was we were what when where which who why will with would""".split()
)


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words, treating simple plurals as singular."""

    words = re.findall(r"[a-z0-9]+", text.lower().replace("’", "'").replace("'s", ""))
    return [
        word[:-1] if len(word) > 3 and word[-1] == "s" and word[-2] != "s" else word
        for word in words
        if word not in STOP_WORDS
    ]


def bm25_scores(query: str, texts: list[str]) -> list[float]:
    documents = [Counter(tokenize(text)) for text in texts]
    lengths = [sum(document.values()) for document in documents]
    average = sum(lengths) / len(lengths) if any(lengths) else 1.0
    scores = [0.0] * len(texts)
    for term in set(tokenize(query)):
        found = sum(term in document for document in documents)
        weight = math.log(1 + (len(texts) - found + 0.5) / (found + 0.5))
        for index, document in enumerate(documents):
            count = document[term]
            if count:
                norm = K1 * (1 - B + B * lengths[index] / average)
                scores[index] += weight * count * (K1 + 1) / (count + norm)
    return scores
