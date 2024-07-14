"""Turn raw messages into model inputs.

Two views of a message are used:
* a bag of words (token counts) for the text models, and
* a handful of numeric "shape" statistics for the models that need a small,
  dense set of predictors (LDA, QDA, KNN).
"""
from __future__ import annotations

import re


URL_RE = re.compile(r"(https?://\S+|www\.\S+|\S+\.(com|net|org|co\.uk)\b)", re.I)
MONEY_RE = re.compile(r"[£$€]\s?\d[\d,.]*|\d+\s?(p|pence|pounds?|dollars?)\b", re.I)
PHONE_RE = re.compile(r"\b\d{5,}\b")
NUM_RE = re.compile(r"\b\d+\b")


def normalise(text: str) -> str:
    """Lower-case and replace URLs, prices, long numbers and other numbers with placeholder tokens."""
    text = URL_RE.sub(" urltoken ", text)
    text = MONEY_RE.sub(" moneytoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = NUM_RE.sub(" numtoken ", text)
    return text.lower()
