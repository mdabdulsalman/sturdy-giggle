"""Compare the candidate classifiers with cross-validation.

Run with:  python -m spamfilter.train
"""
from __future__ import annotations

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .data import load
from .models import candidates

SEED = 613


def main() -> None:
    df = load()
    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.spam, test_size=0.2, stratify=df.spam, random_state=SEED
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"train {len(X_train)}  test {len(X_test)}  spam share {df.spam.mean():.1%}")

    for cand in candidates():
        search = GridSearchCV(cand.pipeline, cand.grid or {}, cv=folds, scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)
        print(f"  {cand.label:38s} cv error {1 - search.best_score_:.3%}  best {search.best_params_}")


if __name__ == "__main__":
    main()
