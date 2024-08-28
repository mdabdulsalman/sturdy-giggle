"""Interactive spam checker.  Run with:  streamlit run app.py"""
from __future__ import annotations

import html
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from spamfilter.explain import display, explain, word_weights
from spamfilter.train import MODEL_FILE, REPORT_DIR, FIG_DIR, main as train

st.set_page_config(page_title="SMS Spam Filter", page_icon="✉️", layout="wide")

EXAMPLES = {
    "Prize scam": "CONGRATS! You have won a £500 voucher. Text CLAIM to 80086 now to collect your prize. T&Cs apply",
    "Friend": "hey are we still on for dinner tonight? I'll be there around 8, save me a seat",
    "Delivery scam": "Your parcel is on hold due to an unpaid fee of $1.99. Pay now at www.parcel-redelivery-help.com",
    "Work": "Running 10 mins late for the meeting, can you start without me? Sorry!",
    "Promo": "FREE ringtone for you! Reply YES to get the top 10 hits sent to your phone every week",
}


@st.cache_resource(show_spinner="Training the model for the first time…")
def load_model():
    if not Path(MODEL_FILE).exists():
        train()
    bundle = joblib.load(MODEL_FILE)
    return bundle["model"], bundle["meta"]


def highlight(pieces: list[tuple[str, float]]) -> str:
    out = []
    for text, w in pieces:
        safe = html.escape(text).replace("\n", "<br>")
        if abs(w) < 0.3 or text.isspace():
            out.append(safe)
            continue
        alpha = min(abs(w) / 4, 1) * 0.55 + 0.1
        colour = f"rgba(220,38,38,{alpha:.2f})" if w > 0 else f"rgba(22,163,74,{alpha:.2f})"
        out.append(f'<span title="{w:+.2f}" style="background:{colour};border-radius:4px;padding:1px 3px">{safe}</span>')
    return "<div style='font-size:1.15rem;line-height:2'>" + "".join(out) + "</div>"


model, meta = load_model()

st.title("✉️ SMS Spam Filter")
st.caption(
    f"{meta['label']} trained on {meta['n_messages']:,} labelled text messages "
    "(UCI SMS Spam Collection). Paste a message to see how it is scored and why."
)

check, compare, about = st.tabs(["Check a message", "Model comparison", "How it works"])

with check:
    left, right = st.columns([3, 2])
    with left:
        preset = st.query_params.get("example")
        choice = st.radio("Try an example", list(EXAMPLES), horizontal=True,
                          index=list(EXAMPLES).index(preset) if preset in EXAMPLES else None)
        text = st.text_area("Message", value=EXAMPLES.get(choice, ""), height=130,
                            placeholder="Paste or type a text message…")
    with right:
        threshold = st.slider(
            "Spam threshold", 0.01, 0.99, float(meta["threshold"]), 0.01,
            help="Messages scoring at or above this go to the spam folder. "
                 "Lower catches more spam but hides more real messages.",
        )
        t = meta["test_at_threshold"]
        st.caption(
            f"Default {meta['threshold']} was picked by cross-validation so at most 1 in 200 real "
            f"messages is flagged. On held-out messages it catches {t['spam_caught']:.0%} of spam "
            f"and flags {t['ham_flagged']:.1%} of real messages."
        )

    if text.strip():
        p = float(model.predict_proba([text])[0, 1])
        is_spam = p >= threshold
        c1, c2 = st.columns(2)
        c1.metric("Spam probability", f"{p:.1%}")
        c2.metric("Verdict", "🚫 Spam" if is_spam else "✅ Not spam")
        st.progress(p)

        msg_col, table_col = st.columns([3, 2], gap="large")
        with msg_col:
            st.markdown("**Which words pushed the score** (red = towards spam, green = towards real; "
                        "hover for the weight)")
            st.markdown(highlight(explain(model, text)), unsafe_allow_html=True)

        analyse = model.named_steps["words"].build_analyzer()
        weights = word_weights(model)
        used = {tok: weights[tok] for tok in analyse(text) if tok in weights}
        with table_col:
            st.markdown("**Strongest words**")
            if used:
                df = (pd.DataFrame({"word": [display(k) for k in used], "log-odds": list(used.values())})
                      .sort_values("log-odds", key=abs, ascending=False).head(10))
                st.dataframe(df.style.format({"log-odds": "{:+.2f}"}), hide_index=True, width="stretch")
            else:
                st.caption("None of these words appear in the training vocabulary.")

with compare:
    results = pd.read_csv(REPORT_DIR / "results.csv")
    pct = ["train_error", "cv_error", "test_error", "test_ham_flagged", "test_spam_caught"]
    shown = results.copy()
    for c in pct:
        shown[c] = (shown[c] * 100).round(2).astype(str) + "%"
    shown["test_auc"] = shown["test_auc"].round(4)
    st.markdown("Six classifiers, each tuned by 5-fold cross-validation on the training split "
                "and scored once on a held-out 20% test split (threshold 0.5).")
    st.dataframe(shown, hide_index=True)
    lasso = json.loads((REPORT_DIR / "lasso_words.json").read_text())
    st.caption(f"The LASSO model keeps only {lasso['kept']} of {lasso['vocabulary']:,} words, with "
               "almost the same error as ridge, which keeps all of them.")
    a, b = st.columns(2)
    a.image(str(FIG_DIR / "roc.png"))
    b.image(str(FIG_DIR / "threshold.png"))
    st.image(str(FIG_DIR / "cv_curves.png"))
    a, b = st.columns(2)
    a.image(str(FIG_DIR / "top_words.png"))
    b.image(str(FIG_DIR / "confusion.png"))

with about:
    st.markdown((Path(__file__).parent / "docs" / "how-it-works.md").read_text(encoding="utf-8"))
