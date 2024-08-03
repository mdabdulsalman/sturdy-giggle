"""Compare the candidate classifiers, pick one, choose its decision threshold and save everything.

Run with:  python -m spamfilter.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from .data import load
from .models import candidates

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "spam_model.joblib"
REPORT_DIR = ROOT / "reports"
SEED = 613
MAX_HAM_FLAGGED = 0.005  # at most 1 in 200 real messages may be sent to the spam folder


def rates(y_true, p_spam, threshold=0.5) -> dict:
    pred = (p_spam >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "error_rate": float((fp + fn) / len(y_true)),
        "ham_flagged": float(fp / (fp + tn)),
        "spam_caught": float(tp / (tp + fn)),
        "auc": float(roc_auc_score(y_true, p_spam)),
    }


def pick_threshold(y, p_spam) -> float:
    """Lowest threshold (most spam caught) that keeps the ham-flagged rate within budget."""
    for t in np.linspace(0.01, 0.99, 99):
        pred = p_spam >= t
        if (pred & (y == 0)).sum() / (y == 0).sum() <= MAX_HAM_FLAGGED:
            return float(round(t, 2))
    return 0.99


def main() -> None:
    df = load()
    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.spam, test_size=0.2, stratify=df.spam, random_state=SEED
    )
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"train {len(X_train)}  test {len(X_test)}  spam share {df.spam.mean():.1%}")

    rows, fitted = [], {}
    for cand in candidates():
        search = GridSearchCV(cand.pipeline, cand.grid or {}, cv=folds, scoring="accuracy",
                              return_train_score=True, n_jobs=-1)
        search.fit(X_train, y_train)
        res = pd.DataFrame(search.cv_results_)
        model = search.best_estimator_
        fitted[cand.name] = model
        test = rates(y_test, model.predict_proba(X_test)[:, 1])
        train_err = 1 - model.score(X_train, y_train)
        rows.append({"model": cand.label, "name": cand.name, "family": cand.family,
                     "best_setting": ", ".join(f"{k.split('__')[-1]}={float(v):.3g}" for k, v in search.best_params_.items()) or "none",
                     "train_error": train_err, "cv_error": 1 - search.best_score_,
                     "test_error": test["error_rate"], "test_ham_flagged": test["ham_flagged"],
                     "test_spam_caught": test["spam_caught"], "test_auc": test["auc"]})
        print(f"  {cand.label:38s} cv error {1 - search.best_score_:.3%}  test error {test['error_rate']:.3%}")

    results = pd.DataFrame(rows).sort_values("cv_error").reset_index(drop=True)
    best_name = results.name[0]
    best = fitted[best_name]

    # Decision threshold from out-of-fold training predictions, never from the test set.
    oof = cross_val_predict(clone(best), X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    threshold = pick_threshold(y_train, oof)
    final_test = rates(y_test, best.predict_proba(X_test)[:, 1], threshold)
    print(f"chosen: {best_name}, threshold {threshold}: {final_test}")

    # Refit the chosen model on all data for the app.
    final_model = clone(best).fit(df.text, df.spam)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    meta = {"name": best_name, "label": results.model[0], "threshold": threshold,
            "test_at_threshold": final_test, "n_messages": int(len(df))}
    joblib.dump({"model": final_model, "meta": meta}, MODEL_FILE)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results.drop(columns="name").to_csv(REPORT_DIR / "results.csv", index=False)
    (REPORT_DIR / "chosen_model.json").write_text(json.dumps(meta, indent=2))
    lasso = fitted["logistic_lasso"]
    n_vocab = len(lasso.named_steps["words"].vocabulary_)
    n_kept = int((lasso.named_steps["clf"].coef_ != 0).sum())
    (REPORT_DIR / "lasso_words.json").write_text(json.dumps({"vocabulary": n_vocab, "kept": n_kept}))
    print(f"LASSO keeps {n_kept} of {n_vocab} words")


if __name__ == "__main__":
    main()
