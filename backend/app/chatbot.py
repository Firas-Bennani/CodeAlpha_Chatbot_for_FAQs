"""Hybrid TF-IDF + sentence-transformers matching engine.

Lexical retrieval (cheap) generates a short list of candidates, then a
semantic re-ranker (more expensive) scores them. The combined score
drives a three-tier confidence ladder used by the frontend.
"""
from __future__ import annotations

import logging
import random
import time
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .data_loader import load_faqs
from .preprocessing import Preprocessor

logger = logging.getLogger(__name__)


class Chatbot:
    """End-to-end retrieval bot for the NovaShop FAQ corpus."""

    def __init__(self, faqs: Optional[List[dict]] = None) -> None:
        self.faqs: List[dict] = faqs if faqs is not None else load_faqs()
        if not self.faqs:
            raise ValueError("Chatbot requires at least one FAQ to initialize.")

        self.preprocessor = Preprocessor()
        self._questions = [f["question"] for f in self.faqs]
        self._processed = [self.preprocessor.transform(q) for q in self._questions]

        # Lexical layer: TF-IDF over unigrams + bigrams.
        t0 = time.perf_counter()
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(self._processed)
        logger.info(
            "Fitted TF-IDF on %d FAQs in %.2fs (vocab=%d)",
            len(self.faqs),
            time.perf_counter() - t0,
            len(self._vectorizer.vocabulary_),
        )

        # Semantic layer: cached sentence embeddings for raw questions.
        t0 = time.perf_counter()
        self._embedder = self._load_embedder()
        self._embeddings = self._encode(self._questions)
        logger.info(
            "Encoded %d FAQs with %s in %.2fs",
            len(self.faqs),
            config.EMBEDDING_MODEL_NAME,
            time.perf_counter() - t0,
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def answer(self, query: str) -> dict:
        """Return the best response payload for ``query``.

        The payload always contains ``answer``, ``confidence``,
        ``matched_question``, ``category``, ``suggestions``, and a
        synthetic ``typing_delay_ms`` hint used by the frontend.
        """
        if not query or not query.strip():
            return self._fallback("Could you share a bit more detail so I can help?")

        processed = self.preprocessor.transform(query)
        if not processed:
            return self._fallback("Could you rephrase that? I didn't catch any keywords.")

        # Lexical retrieval.
        query_vec = self._vectorizer.transform([processed])
        tfidf_scores = cosine_similarity(query_vec, self._tfidf_matrix).ravel()
        top_k = min(config.TOP_K_CANDIDATES, len(self.faqs))
        top_idx = np.argpartition(-tfidf_scores, top_k - 1)[:top_k]
        top_idx = top_idx[np.argsort(-tfidf_scores[top_idx])]

        # Semantic re-ranking against the short list only.
        query_emb = self._encode([query])
        candidate_emb = self._embeddings[top_idx]
        semantic_scores = cosine_similarity(query_emb, candidate_emb).ravel()

        combined = (
            config.TFIDF_WEIGHT * tfidf_scores[top_idx]
            + config.SEMANTIC_WEIGHT * semantic_scores
        )
        order = np.argsort(-combined)
        ranked_idx = top_idx[order]
        ranked_scores = combined[order]

        best_idx = int(ranked_idx[0])
        best_score = float(ranked_scores[0])
        best = self.faqs[best_idx]

        confidence = self._confidence(best_score)
        suggestions = self._build_suggestions(ranked_idx, best_idx, limit=3)

        logger.info(
            "query=%r matched=%r score=%.3f confidence=%s",
            query, best["question"], best_score, confidence,
        )

        if confidence == "high":
            answer_text = best["answer"]
        elif confidence == "medium":
            answer_text = (
                f"I think you might be asking about *{best['question']}*.\n\n"
                f"{best['answer']}"
            )
        else:
            return self._fallback(
                "I'm not sure I have a great answer for that one. "
                "Would you like to **talk to a human agent**, or pick a topic below?",
                category="general",
            )

        return {
            "answer": answer_text,
            "confidence": confidence,
            "matched_question": best["question"],
            "category": best.get("category", "general"),
            "suggestions": suggestions,
            "typing_delay_ms": self._typing_delay(answer_text),
        }

    def starter_suggestions(self, limit: int = 6) -> List[dict]:
        """Return a category-diverse set of starter questions for the UI."""
        bucket: dict[str, dict] = {}
        for faq in self.faqs:
            cat = faq.get("category", "general")
            if cat not in bucket and faq.get("source") == "curated":
                bucket[cat] = faq
            if len(bucket) >= limit:
                break
        # Top up if curated coverage was thin.
        if len(bucket) < limit:
            for faq in self.faqs:
                cat = faq.get("category", "general")
                if cat not in bucket:
                    bucket[cat] = faq
                if len(bucket) >= limit:
                    break
        out = list(bucket.values())[:limit]
        return [
            {"id": f["id"], "question": f["question"], "category": f.get("category", "general")}
            for f in out
        ]

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _confidence(self, score: float) -> str:
        if score >= config.HIGH_CONFIDENCE_THRESHOLD:
            return "high"
        if score >= config.MEDIUM_CONFIDENCE_THRESHOLD:
            return "medium"
        return "low"

    def _build_suggestions(
        self,
        ranked_idx: np.ndarray,
        best_idx: int,
        limit: int,
    ) -> List[dict]:
        suggestions: list[dict] = []
        for idx in ranked_idx:
            idx_i = int(idx)
            if idx_i == best_idx:
                continue
            faq = self.faqs[idx_i]
            suggestions.append({
                "id": faq["id"],
                "question": faq["question"],
                "category": faq.get("category", "general"),
            })
            if len(suggestions) >= limit:
                break
        return suggestions

    def _fallback(self, message: str, category: str = "general") -> dict:
        # Surface one curated FAQ per major category as quick replies.
        seen: set[str] = set()
        suggestions: list[dict] = []
        for faq in self.faqs:
            cat = faq.get("category", "general")
            if cat in seen or cat == "general":
                continue
            seen.add(cat)
            suggestions.append({
                "id": faq["id"],
                "question": faq["question"],
                "category": cat,
            })
            if len(suggestions) >= 4:
                break
        return {
            "answer": message,
            "confidence": "low",
            "matched_question": None,
            "category": category,
            "suggestions": suggestions,
            "typing_delay_ms": self._typing_delay(message),
        }

    def _typing_delay(self, text: str) -> int:
        # Roughly mimic human typing speed (~80 WPM) with jitter, clamped.
        words = max(1, len(text.split()))
        base = int(words * 55)
        jitter = random.randint(-120, 180)
        return max(
            config.MIN_TYPING_DELAY_MS,
            min(config.MAX_TYPING_DELAY_MS, base + jitter),
        )

    def _load_embedder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(config.EMBEDDING_MODEL_NAME)

    def _encode(self, texts: List[str]) -> np.ndarray:
        return np.asarray(
            self._embedder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        )
