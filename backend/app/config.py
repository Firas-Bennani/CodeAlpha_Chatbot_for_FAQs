"""Central configuration for the NovaShop Support chatbot.

Keep all tunable knobs here so the rest of the code stays declarative.
"""
from __future__ import annotations

from pathlib import Path

BACKEND_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BACKEND_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
FAQ_PATH: Path = DATA_DIR / "faqs.json"

FRONTEND_DIR: Path = BACKEND_DIR.parent / "frontend"

# Sentence-transformers model used as the semantic re-ranker.
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

# Hybrid scoring weights.
TFIDF_WEIGHT: float = 0.4
SEMANTIC_WEIGHT: float = 0.6

# Confidence thresholds applied to the combined score.
HIGH_CONFIDENCE_THRESHOLD: float = 0.55
MEDIUM_CONFIDENCE_THRESHOLD: float = 0.35

# Number of top lexical candidates fed into the semantic re-ranker.
TOP_K_CANDIDATES: int = 5

# Synthetic typing delay returned to the frontend, in milliseconds.
MIN_TYPING_DELAY_MS: int = 400
MAX_TYPING_DELAY_MS: int = 1400

# Categories used across the dataset and UI.
CATEGORIES: tuple[str, ...] = (
    "orders",
    "shipping",
    "returns",
    "payments",
    "account",
    "products",
    "promotions",
    "general",
)
