"""Unit tests for the NLTK preprocessing pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest

from app.preprocessing import Preprocessor


@pytest.fixture(scope="module")
def pp() -> Preprocessor:
    return Preprocessor()


def test_lowercases_and_strips_punctuation(pp):
    out = pp.transform("HELLO, World!!!")
    assert out == "hello world"


def test_removes_urls_and_emails(pp):
    out = pp.transform("Contact support@novashop.com or visit https://novashop.com/help")
    assert "novashop" not in out  # URL/email scrubbed entirely
    assert "support" not in out
    assert "contact" in out
    assert "visit" in out


def test_removes_html_tags(pp):
    out = pp.transform("<p>Track <b>your</b> order</p>")
    assert "<" not in out and ">" not in out
    assert "track" in out
    assert "order" in out


def test_preserves_negations(pp):
    out = pp.transform("My order is not delivered")
    tokens = out.split()
    assert "not" in tokens, f"'not' was stripped from: {tokens!r}"
    assert "delivered" in tokens


def test_lemmatizes_plurals(pp):
    out = pp.transform("packages are arriving late")
    tokens = out.split()
    assert "package" in tokens
    assert "packages" not in tokens


def test_empty_input_returns_empty_string(pp):
    assert pp.transform("") == ""
    assert pp.transform(None) == ""


def test_drops_standard_stopwords(pp):
    out = pp.transform("the quick brown fox")
    tokens = out.split()
    assert "the" not in tokens
    assert "quick" in tokens
    assert "fox" in tokens


def test_keeps_isolated_digits(pp):
    out = pp.transform("order 12345 has 3 items")
    tokens = out.split()
    assert "12345" in tokens
    assert "3" in tokens
