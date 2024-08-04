"""Per-word explanations for the bag-of-words models (log-odds each word adds towards spam)."""
from __future__ import annotations

import re

import numpy as np
from sklearn.pipeline import Pipeline


PLACEHOLDERS = {
    "urltoken": "[link]",
    "moneytoken": "[price]",
    "phonetoken": "[long number]",
    "numtoken": "[number]",
}


def display(token: str) -> str:
    """Readable name for a vocabulary token."""
    return PLACEHOLDERS.get(token, token)


def word_weights(model: Pipeline) -> dict[str, float]:
    """Log-odds weight of each vocabulary word: positive pushes towards spam, negative towards ham."""
    vec, clf = model.named_steps["words"], model.named_steps["clf"]
    if hasattr(clf, "coef_"):  # logistic regression
        w = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):  # naive Bayes
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        raise TypeError(f"no word weights for {type(clf).__name__}")
    return dict(zip(vec.get_feature_names_out(), np.asarray(w, dtype=float)))


def explain(model: Pipeline, text: str) -> list[tuple[str, float]]:
    """Split `text` into pieces, each paired with the weight of the words it contains (0 for unknown)."""
    weights = word_weights(model)
    analyse = model.named_steps["words"].build_analyzer()
    pieces = re.split(r"(\s+)", text)
    out = []
    for piece in pieces:
        if not piece or piece.isspace():
            out.append((piece, 0.0))
            continue
        out.append((piece, float(sum(weights.get(tok, 0.0) for tok in analyse(piece)))))
    return out


def top_words(model: Pipeline, n: int = 15) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """The `n` strongest spam words and the `n` strongest ham words."""
    items = sorted(word_weights(model).items(), key=lambda kv: kv[1])
    return items[::-1][:n], items[:n]
