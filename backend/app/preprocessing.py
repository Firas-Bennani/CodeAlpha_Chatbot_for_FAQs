"""Text preprocessing pipeline built on NLTK.

The :class:`Preprocessor` normalizes raw user input so the lexical
matcher (TF-IDF) sees a stable, deduplicated token stream.

On first import it transparently downloads any missing NLTK resources
(``punkt``, ``punkt_tab``, ``stopwords``, ``wordnet``, ``omw-1.4``).
"""
from __future__ import annotations

import logging
import re
from typing import Iterable

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

# Resources required for tokenization and lemmatization.
_REQUIRED_NLTK = (
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
)


def _ensure_nltk_resources() -> None:
    """Download any NLTK packages that aren't already on disk."""
    for path, package in _REQUIRED_NLTK:
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info("Downloading NLTK resource: %s", package)
            nltk.download(package, quiet=True)


_ensure_nltk_resources()


# Negations carry meaning ("not delivered" ≠ "delivered") so they are
# preserved even though they appear in the standard English stopword list.
_NEGATIONS = {"not", "no", "cannot", "never", "without", "none"}
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9\s]")
_MULTISPACE_RE = re.compile(r"\s+")


class Preprocessor:
    """Lower-cased, lemmatized, stopword-filtered token stream."""

    def __init__(self) -> None:
        base_stopwords = set(stopwords.words("english"))
        self._stopwords = base_stopwords - _NEGATIONS
        self._lemmatizer = WordNetLemmatizer()

    def transform(self, text: str) -> str:
        """Return a canonicalized representation of ``text``.

        Empty or non-string inputs collapse to an empty string so the
        downstream vectorizer never sees ``None``.
        """
        if not text or not isinstance(text, str):
            return ""

        text = text.lower()
        text = _URL_RE.sub(" ", text)
        text = _EMAIL_RE.sub(" ", text)
        text = _HTML_RE.sub(" ", text)
        text = _NON_ALPHA_RE.sub(" ", text)
        text = _MULTISPACE_RE.sub(" ", text).strip()

        if not text:
            return ""

        tokens = word_tokenize(text)
        cleaned = self._filter_and_lemmatize(tokens)
        return " ".join(cleaned)

    def _filter_and_lemmatize(self, tokens: Iterable[str]) -> list[str]:
        result: list[str] = []
        for tok in tokens:
            if not tok or tok.isspace():
                continue
            if tok in self._stopwords:
                continue
            if len(tok) == 1 and not tok.isdigit():
                # Drop stray single letters but keep solo digits.
                continue
            result.append(self._lemmatizer.lemmatize(tok))
        return result
