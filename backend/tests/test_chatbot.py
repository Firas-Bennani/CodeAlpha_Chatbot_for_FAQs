"""Integration-style tests for the hybrid Chatbot.

These tests skip if ``sentence-transformers`` cannot load the
embedding model (e.g., no network on first run), so the suite remains
usable in restricted environments.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest

from app.chatbot import Chatbot


FIXTURE_FAQS = [
    {"id": "faq_0001", "question": "How can I track my order?",
     "answer": "Use My Orders for live tracking.", "category": "shipping", "source": "fixture"},
    {"id": "faq_0002", "question": "What is your return policy?",
     "answer": "Returns are accepted within 30 days.", "category": "returns", "source": "fixture"},
    {"id": "faq_0003", "question": "Do you accept Apple Pay?",
     "answer": "Yes, Apple Pay is supported on iOS.", "category": "payments", "source": "fixture"},
    {"id": "faq_0004", "question": "How do I reset my password?",
     "answer": "Use 'Forgot password' on the sign-in page.", "category": "account", "source": "fixture"},
    {"id": "faq_0005", "question": "How long does shipping take?",
     "answer": "Standard shipping is 3-5 business days.", "category": "shipping", "source": "fixture"},
    {"id": "faq_0006", "question": "Can I cancel my order?",
     "answer": "Yes, within 30 minutes of checkout.", "category": "orders", "source": "fixture"},
    {"id": "faq_0007", "question": "Do you ship internationally?",
     "answer": "Yes, to over 90 countries.", "category": "shipping", "source": "fixture"},
    {"id": "faq_0008", "question": "My coupon code isn't working",
     "answer": "Check the spelling and minimum spend.", "category": "promotions", "source": "fixture"},
    {"id": "faq_0009", "question": "How do I delete my account?",
     "answer": "Email privacy@novashop.com.", "category": "account", "source": "fixture"},
    {"id": "faq_0010", "question": "Is the item in stock?",
     "answer": "Stock is shown on each product page.", "category": "products", "source": "fixture"},
]


@pytest.fixture(scope="module")
def bot() -> Chatbot:
    try:
        return Chatbot(faqs=list(FIXTURE_FAQS))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Chatbot initialization failed (likely offline): {exc}")


PARAPHRASE_CASES = [
    ("where is my package?",            "faq_0001"),
    ("I want to send something back",   "faq_0002"),
    ("do you take Apple Pay?",          "faq_0003"),
    ("my coupon isn't working",         "faq_0008"),
    ("how do I close my account?",      "faq_0009"),
]


@pytest.mark.parametrize("query,expected_id", PARAPHRASE_CASES)
def test_paraphrase_matches_expected_faq(bot: Chatbot, query: str, expected_id: str):
    result = bot.answer(query)
    matched = result["matched_question"]
    expected = next(f["question"] for f in FIXTURE_FAQS if f["id"] == expected_id)
    assert matched == expected, (
        f"For query {query!r}, expected {expected!r} but matched {matched!r}"
    )
    # We expect at least medium confidence on these paraphrases.
    assert result["confidence"] in {"high", "medium"}


def test_off_topic_query_falls_back(bot: Chatbot):
    result = bot.answer("what's the weather in Paris?")
    assert result["confidence"] == "low"
    assert result["matched_question"] is None
    assert "human" in result["answer"].lower() or "agent" in result["answer"].lower()


def test_response_shape(bot: Chatbot):
    result = bot.answer("how do I track my order?")
    assert set(result.keys()) >= {
        "answer", "confidence", "matched_question",
        "category", "suggestions", "typing_delay_ms",
    }
    assert isinstance(result["suggestions"], list)
    assert isinstance(result["typing_delay_ms"], int)


def test_empty_query_safe(bot: Chatbot):
    result = bot.answer("")
    assert result["confidence"] == "low"
