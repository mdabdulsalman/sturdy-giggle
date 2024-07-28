"""Candidate classifiers and the hyper-parameter grids searched by cross-validation."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .features import normalise


def bag_of_words(binary: bool = False) -> CountVectorizer:
    return CountVectorizer(
        preprocessor=normalise,
        token_pattern=r"(?u)\b[a-z][a-z']+\b",
        min_df=2,
        binary=binary,
    )


@dataclass
class Candidate:
    name: str
    label: str
    family: str
    pipeline: Pipeline
    grid: dict = field(default_factory=dict)
    knob: str | None = None  # the single tuning parameter plotted against CV error


def candidates() -> list[Candidate]:
    c_grid = np.logspace(-2, 3, 11)
    return [
        Candidate(
            "naive_bayes",
            "Naive Bayes (word counts)",
            "generative",
            Pipeline([("words", bag_of_words()), ("clf", MultinomialNB())]),
            {"clf__alpha": np.logspace(-3, 1, 9)},
            "clf__alpha",
        ),
        Candidate(
            "logistic_ridge",
            "Logistic regression, ridge penalty",
            "discriminative",
            Pipeline([("words", bag_of_words(binary=True)),
                      ("clf", LogisticRegression(l1_ratio=0.0, solver="liblinear", max_iter=2000))]),
            {"clf__C": c_grid},
            "clf__C",
        ),
        Candidate(
            "logistic_lasso",
            "Logistic regression, LASSO penalty",
            "discriminative",
            Pipeline([("words", bag_of_words(binary=True)),
                      ("clf", LogisticRegression(l1_ratio=1.0, solver="liblinear", max_iter=2000))]),
            {"clf__C": c_grid},
            "clf__C",
        ),
    ]
