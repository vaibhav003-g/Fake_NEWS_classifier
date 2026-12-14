import json
import re
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import hashing_trick

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "fake_news_lstm.keras"
CONFIG_PATH = BASE_DIR / "preprocess_config.json"

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")


# ----------------------------------------------------------------------------
# Load model + preprocessing tools once per server process
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_assets():
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    model = load_model(MODEL_PATH)
    cfg = json.loads(CONFIG_PATH.read_text())
    stemmer = PorterStemmer()
    stop = set(stopwords.words("english"))
    return model, cfg, stemmer, stop


try:
    model, cfg, ps, stop = load_assets()
except Exception as e:  # missing files / version mismatch
    st.error(f"Model load nahi hua: {e}")
    st.info(
        "`fake_news_lstm.keras` aur `preprocess_config.json` ko `app.py` ke "
        "same folder me rakho, aur TensorFlow ka version training wale jaisa rakho."
    )
    st.stop()


# ----------------------------------------------------------------------------
# Preprocessing: notebook ke exact same steps
# ----------------------------------------------------------------------------
def clean_title(title: str) -> str:
    words = re.sub("[^a-zA-Z]", " ", str(title)).lower().split()
    return " ".join(ps.stem(w) for w in words if w not in stop)


def predict_probs(cleaned_texts):
    """Return fake-probability for each already-cleaned, non-empty text."""
    seqs = [hashing_trick(t, cfg["voc_size"], hash_function="md5") for t in cleaned_texts]
    padded = pad_sequences(seqs, padding="pre", maxlen=cfg["sent_length"])
    return model.predict(padded, verbose=0).ravel()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(cfg.get("threshold", 0.5)),
        step=0.05,
        help="Fake probability is se upar ho to title 'fake' mana jayega. "
        "Badhane se kam titles fake flag honge, ghatane se zyada.",
    )
    st.divider()
    st.subheader("About")
    st.write(
        "Embedding + LSTM(100) model, sirf **news title** par trained "
        "(Kaggle Fake News dataset)."
    )
    st.caption(
        "⚠️ Ye fact-checker nahi hai. Model title ke words/style se pattern "
        "seekha hai (mostly 2016 US news, English). Kisi important decision ke "
        "liye isko akela proof mat samajhna."
    )

# ----------------------------------------------------------------------------
# Main UI
# ----------------------------------------------------------------------------
st.title("📰 Fake News Detector")
st.write("News headline paste karo, model batayega ki wo reliable lag rahi hai ya unreliable.")

if "history" not in st.session_state:
    st.session_state.history = []
st.session_state.setdefault("title_input", "")

EXAMPLES = {
    "Sample 1": "House Dem Aide: We Didn’t Even See Comey’s Letter Until Jason Chaffetz Tweeted It",
    "Sample 2": "FLYNN: Hillary Clinton, Big Woman on Campus - Breitbart",
    "Sample 3": "Why the Truth Might Get You Fired",
}


def set_example(text):
    st.session_state["title_input"] = text


tab_single, tab_batch = st.tabs(["🔍 Check a headline", "📂 Batch (CSV)"])

# ---------------------------- Single headline -------------------------------
with tab_single:
    st.text_area(
        "News headline",
        key="title_input",
        height=100,
        max_chars=300,
        placeholder="e.g. Obama Organizing Action Partners With Soros-Linked Indivisible...",
    )

    st.caption("Ya koi sample try karo (ye dataset ke titles hain):")
    cols = st.columns(len(EXAMPLES))
    for col, (name, text) in zip(cols, EXAMPLES.items()):
        col.button(name, on_click=set_example, args=(text,), width="stretch")

    if st.button("Analyze", type="primary"):
        title = st.session_state["title_input"].strip()
        if not title:
            st.warning("Pehle headline likho.")
        else:
            cleaned = clean_title(title)
            if not cleaned:
                st.warning(
                    "Is title me model ke liye koi English word nahi bacha "
                    "(sirf stopwords / numbers / symbols). Prediction reliable nahi hogi."
                )
            else:
                prob = float(predict_probs([cleaned])[0])
                is_fake = prob > threshold

                if is_fake:
                    st.error("🚨 Ye headline **unreliable / fake** lag rahi hai.")
                else:
                    st.success("✅ Ye headline **reliable** lag rahi hai.")

                c1, c2 = st.columns(2)
                c1.metric("Fake probability", f"{prob:.1%}")
                c2.metric("Threshold", f"{threshold:.2f}")
                st.progress(min(max(prob, 0.0), 1.0))

                with st.expander("Model ne kya dekha (cleaned text)"):
                    st.code(cleaned)

                st.session_state.history.insert(
                    0,
                    {
                        "Headline": title[:90] + ("…" if len(title) > 90 else ""),
                        "Fake prob": round(prob, 3),
                        "Verdict": "Fake" if is_fake else "Reliable",
                    },
                )

    if st.session_state.history:
        st.subheader("Recent checks")
        st.dataframe(
            pd.DataFrame(st.session_state.history[:10]),
            width="stretch",
            hide_index=True,
        )
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()

# ------------------------------ Batch CSV -----------------------------------
with tab_batch:
    st.write("CSV upload karo jisme headlines ka ek column ho.")
    uploaded = st.file_uploader("CSV file", type=["csv"])

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"CSV read nahi hui: {e}")
            st.stop()

        if df.empty:
            st.warning("CSV khali hai.")
        else:
            default_idx = list(df.columns).index("title") if "title" in df.columns else 0
            col_name = st.selectbox("Headline column", df.columns, index=default_idx)
            st.caption(f"{len(df):,} rows")

            if st.button("Run batch prediction", type="primary"):
                texts = df[col_name].fillna("").astype(str)
                cleaned = texts.map(clean_title)
                valid = cleaned.str.len() > 0

                probs = pd.Series(np.nan, index=df.index, dtype=float)
                if valid.any():
                    with st.spinner("Predicting..."):
                        probs[valid] = predict_probs(cleaned[valid].tolist())

                out = df.copy()
                out["fake_probability"] = probs.round(4)
                out["verdict"] = np.where(
                    probs.isna(), "N/A (empty)", np.where(probs > threshold, "Fake", "Reliable")
                )

                n_fake = int((out["verdict"] == "Fake").sum())
                n_rel = int((out["verdict"] == "Reliable").sum())
                n_na = int((out["verdict"] == "N/A (empty)").sum())
                m1, m2, m3 = st.columns(3)
                m1.metric("Fake", f"{n_fake:,}")
                m2.metric("Reliable", f"{n_rel:,}")
                m3.metric("Skipped (empty)", f"{n_na:,}")

                st.dataframe(out, width="stretch", hide_index=True)
                st.download_button(
                    "Download results (CSV)",
                    out.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                )
