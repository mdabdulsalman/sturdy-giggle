import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from spamfilter.explain import display, explain, word_weights
from spamfilter.features import STAT_COLUMNS, message_stats, normalise
from spamfilter.models import bag_of_words, candidates
from sklearn.linear_model import LogisticRegression

SPAM = ["WIN a £100 prize! text WIN to 80086", "free entry call 09061234567 now", "claim your prize at www.win.com"]
HAM = ["see you at lunch", "are you coming home tonight", "thanks for the help today"]


def test_normalise_replaces_numbers_links_and_prices():
    out = normalise("Call 09061234567 or visit www.example.com to win £250 in 2 days &amp; more")
    assert "phonetoken" in out and "urltoken" in out and "moneytoken" in out and "numtoken" in out
    assert "09061234567" not in out and "&amp;" not in out


def test_message_stats_shape_and_flags():
    df = message_stats(["FREE!!! visit www.x.com", "ok see you"])
    assert list(df.columns) == STAT_COLUMNS
    assert df.loc[0, "exclamations"] == 3 and df.loc[0, "has_url"] == 1
    assert df.loc[1, "has_url"] == 0 and df.loc[1, "upper_share"] == 0


@pytest.fixture
def tiny_model():
    model = Pipeline([("words", bag_of_words()), ("clf", LogisticRegression(C=10))])
    model.named_steps["words"].min_df = 1
    return model.fit(SPAM + HAM, [1] * 3 + [0] * 3)


def test_word_weights_sign(tiny_model):
    w = word_weights(tiny_model)
    assert w["prize"] > 0 and w["you"] < 0


def test_explain_keeps_original_text(tiny_model):
    text = "You won a prize!"
    pieces = explain(tiny_model, text)
    assert "".join(p for p, _ in pieces) == text
    assert dict(pieces)["prize!"] > 0


def test_display_names():
    assert display("urltoken") == "[link]" and display("hello") == "hello"


@pytest.mark.parametrize("cand", candidates(), ids=lambda c: c.name)
def test_every_candidate_fits_and_predicts_probabilities(cand):
    texts = (SPAM + HAM) * 5
    y = np.array(([1] * 3 + [0] * 3) * 5)
    model = cand.pipeline
    if cand.name == "knn":
        model.set_params(clf__n_neighbors=3)
    if cand.name == "qda":
        model.set_params(clf__reg_param=0.5)  # tiny sample: singular covariance otherwise
    p = model.fit(texts, y).predict_proba(["free prize call now", "see you tonight"])[:, 1]
    assert p.shape == (2,) and np.all((p >= 0) & (p <= 1))
