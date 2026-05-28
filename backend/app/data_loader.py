"""Load and persist the normalized FAQ dataset."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

from . import config

logger = logging.getLogger(__name__)


def load_faqs(path: Path | None = None) -> List[dict]:
    """Read ``faqs.json`` from disk.

    Raises FileNotFoundError with a helpful hint if the dataset has not
    been built yet — the operator should run ``scripts/build_dataset.py``.
    """
    target = path or config.FAQ_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"FAQ dataset not found at {target}. "
            "Run `python scripts/build_dataset.py` first."
        )
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of FAQs at {target}.")
    logger.info("Loaded %d FAQs from %s", len(data), target)
    return data


def save_faqs(records: List[dict], path: Path | None = None) -> None:
    """Persist the normalized FAQ list."""
    target = path or config.FAQ_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)
    logger.info("Wrote %d FAQs to %s", len(records), target)
