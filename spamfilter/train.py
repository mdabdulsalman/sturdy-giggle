"""Compare the candidate classifiers, pick one, choose its decision threshold and save everything.

Run with:  python -m spamfilter.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from .data import load
from .explain import display, top_words
from .models import candidates

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "spam_model.joblib"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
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

    rows, curves, fitted = [], {}, {}
    for cand in candidates():
        search = GridSearchCV(cand.pipeline, cand.grid or {}, cv=folds, scoring="accuracy",
                              return_train_score=True, n_jobs=-1)
        search.fit(X_train, y_train)
        res = pd.DataFrame(search.cv_results_)
        if cand.knob:
            curves[cand.name] = (cand.label, cand.knob,
                                 res[f"param_{cand.knob}"].astype(float).to_numpy(),
                                 1 - res.mean_train_score.to_numpy(), 1 - res.mean_test_score.to_numpy(),
                                 res.std_test_score.to_numpy() / np.sqrt(folds.n_splits))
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

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results.drop(columns="name").to_csv(REPORT_DIR / "results.csv", index=False)
    (REPORT_DIR / "chosen_model.json").write_text(json.dumps(meta, indent=2))
    lasso = fitted["logistic_lasso"]
    n_vocab = len(lasso.named_steps["words"].vocabulary_)
    n_kept = int((lasso.named_steps["clf"].coef_ != 0).sum())
    (REPORT_DIR / "lasso_words.json").write_text(json.dumps({"vocabulary": n_vocab, "kept": n_kept}))
    print(f"LASSO keeps {n_kept} of {n_vocab} words")

    plot_curves(curves)
    plot_roc(fitted, X_test, y_test)
    plot_threshold(y_train, oof, threshold)
    plot_top_words(final_model)
    plot_confusion(y_test, best.predict_proba(X_test)[:, 1], threshold)


def plot_curves(curves) -> None:
    fig, axes = plt.subplots(1, len(curves), figsize=(4 * len(curves), 3.4))
    for ax, (label, knob, x, train_err, cv_err, se) in zip(axes, curves.values()):
        order = np.argsort(x)
        x, train_err, cv_err, se = x[order], train_err[order], cv_err[order], se[order]
        ax.plot(x, train_err, "o-", label="training error", color="#94a3b8")
        ax.errorbar(x, cv_err, yerr=se, fmt="o-", label="5-fold CV error", color="#2563eb", capsize=3)
        if knob.endswith(("C", "alpha")):
            ax.set_xscale("log")
        if knob.endswith("n_neighbors"):
            ax.set_xscale("log")
            ax.invert_xaxis()  # flexibility grows to the right
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(knob.split("__")[-1])
        ax.set_ylabel("error rate")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cv_curves.png", dpi=150)
    plt.close(fig)


def plot_roc(fitted, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, model in fitted.items():
        p = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set_xlabel("real messages flagged (false positive rate)")
    ax.set_ylabel("spam caught (true positive rate)")
    ax.set_title("ROC curves on the test set")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc.png", dpi=150)
    plt.close(fig)


def plot_threshold(y, p, chosen) -> None:
    ts = np.linspace(0.01, 0.99, 99)
    flagged = [((p >= t) & (y == 0)).sum() / (y == 0).sum() for t in ts]
    caught = [((p >= t) & (y == 1)).sum() / (y == 1).sum() for t in ts]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(ts, caught, label="spam caught", color="#16a34a")
    ax.plot(ts, flagged, label="real messages flagged", color="#dc2626")
    ax.axvline(chosen, ls="--", color="black", lw=1)
    ax.text(chosen + 0.01, 0.5, f"chosen threshold {chosen}", fontsize=8)
    ax.set_xlabel("spam probability threshold")
    ax.set_ylabel("share of messages")
    ax.set_title("Threshold trade-off (out-of-fold training predictions)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold.png", dpi=150)
    plt.close(fig)


def plot_top_words(model) -> None:
    spam, ham = top_words(model, 12)
    words = [display(w) for w, _ in ham[::-1]] + [display(w) for w, _ in spam[::-1]]
    vals = [v for _, v in ham[::-1]] + [v for _, v in spam[::-1]]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(words, vals, color=["#16a34a" if v < 0 else "#dc2626" for v in vals])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("log-odds towards spam")
    ax.set_title("Words that move a message most")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "top_words.png", dpi=150)
    plt.close(fig)


def plot_confusion(y, p, threshold) -> None:
    cm = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["predicted ham", "predicted spam"])
    ax.set_yticks([0, 1], ["actual ham", "actual spam"])
    ax.set_title(f"Test set at threshold {threshold}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
