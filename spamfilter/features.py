"""Turn raw messages into model inputs.

Two views of a message are used:
* a bag of words (token counts) for the text models, and
* a handful of numeric "shape" statistics for the models that need a small,
  dense set of predictors (LDA, QDA, KNN).
"""
from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\S+\.(com|net|org|co\.uk)\b)", re.I)
MONEY_RE = re.compile(r"[£$€]\s?\d[\d,.]*|\d+\s?(p|pence|pounds?|dollars?)\b", re.I)
PHONE_RE = re.compile(r"\b\d{5,}\b")
NUM_RE = re.compile(r"\b\d+\b")


def normalise(text: str) -> str:
    """Lower-case and replace URLs, prices, long numbers and other numbers with placeholder tokens."""
    text = html.unescape(text)
    text = URL_RE.sub(" urltoken ", text)
    text = MONEY_RE.sub(" moneytoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = NUM_RE.sub(" numtoken ", text)
    return text.lower()


STAT_COLUMNS = [
    "log_length",
    "word_count",
    "digit_share",
    "upper_share",
    "exclamations",
    "has_url",
    "has_money",
    "has_phone",
]


def message_stats(texts) -> pd.DataFrame:
    """Numeric summary of each message (length, digits, capitals, links, prices, phone numbers)."""
    rows = []
    for t in texts:
        n = max(len(t), 1)
        letters = sum(c.isalpha() for c in t) or 1
        rows.append(
            (
                np.log1p(len(t)),
                len(t.split()),
                sum(c.isdigit() for c in t) / n,
                sum(c.isupper() for c in t) / letters,
                t.count("!"),
                int(bool(URL_RE.search(t))),
                int(bool(MONEY_RE.search(t))),
                int(bool(PHONE_RE.search(t))),
            )
        )
    return pd.DataFrame(rows, columns=STAT_COLUMNS)


class MessageStats(BaseEstimator, TransformerMixin):
    """scikit-learn wrapper around `message_stats` so it can sit inside a Pipeline."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return message_stats(X).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(STAT_COLUMNS)
