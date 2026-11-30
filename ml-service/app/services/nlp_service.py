"""NLP service for resume ↔ job-description analysis.

This module holds the text-processing pipeline used by the resume analyzer:

    raw text → normalise → tokenise → remove stopwords → comparable text

Technical symbols are deliberately preserved so skill names survive cleaning:

* ``C++`` / ``C#``   — ``+`` and ``#`` are allowed characters
* ``.NET``           — dots are kept, so the leading dot is not lost
* ``Node.js`` / ``React.js`` — internal dots survive
* ``CI/CD`` / ``REST API``   — slashes survive, spaces are normalised

No stemming or lemmatisation is applied: it would collapse distinct technical
terms (``React``/``reactive``, ``Java``/``JavaScript``) and damage skill names.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Sequence, Tuple

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Typographic characters that would otherwise split or corrupt tokens.
_CHAR_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": " ",
        "\u00a0": " ",
    }
)

# Everything that is not a letter, digit, or a technical symbol we must keep.
_DISALLOWED_CHARS_RE = re.compile(r"[^a-z0-9+#./_\-\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_SPLIT_RE = re.compile(r"\s+")

# Characters trimmed from the edges of a token before stopword filtering.
# "+" and "#" are intentionally absent: they are part of C++ / C#.
# Only the given edge is trimmed, so "c++" survives intact.
_LEADING_TRIM = "-._/"
_TRAILING_TRIM = "-._/"

# Resume/JD boilerplate that carries no signal for text similarity.
DOMAIN_STOPWORDS = frozenset(
    {
        "ability", "across", "also", "and/or", "applicant", "candidate", "candidates",
        "company", "etc", "e.g", "experience", "experienced", "familiar", "familiarity",
        "good", "including", "knowledge", "like", "must", "new", "plus", "preferred",
        "preferably", "requirements", "responsibilities", "required", "role", "should",
        "strong", "team", "teams", "using", "well", "will", "work", "worked", "working",
        "year", "years",
    }
)

STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS


def normalize_text(text: str) -> str:
    """Lowercase, unify unicode, strip noise and collapse whitespace.

    Technical symbols (``+ # . / - _``) are preserved on purpose.
    """
    if not text or not isinstance(text, str):
        return ""

    normalized = unicodedata.normalize("NFKC", text).translate(_CHAR_TRANSLATION).lower()
    normalized = _DISALLOWED_CHARS_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


def tokenize(text: str) -> List[str]:
    """Split normalised text into tokens, keeping ``c++`` and ``node.js`` intact."""
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens: List[str] = []
    for raw_token in _TOKEN_SPLIT_RE.split(normalized):
        token = raw_token.lstrip(_LEADING_TRIM).rstrip(_TRAILING_TRIM)
        if token:
            tokens.append(token)
    return tokens


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    """Drop English/boilerplate stopwords while keeping single-letter skills like ``c``."""
    return [token for token in tokens if token not in STOPWORDS]


def preprocess_text(text: str) -> str:
    """Return the comparable form of a document (lowercase, no stopwords)."""
    return " ".join(remove_stopwords(tokenize(text)))


class NLPService:
    """Entry point for the NLP pipeline used by the HTTP layer."""

    stopwords: frozenset = STOPWORDS

    def normalize_text(self, text: str) -> str:
        """Return cleaned, normalised text suitable for vectorisation."""
        return normalize_text(text)

    def tokenize(self, text: str) -> List[str]:
        """Return cleaned tokens, with technical symbols preserved."""
        return tokenize(text)

    def preprocess_text(self, text: str) -> str:
        """Return the stopword-filtered document string."""
        return preprocess_text(text)
