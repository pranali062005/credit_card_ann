import os
import pickle
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL_PATH = "annk.pkl"

st.set_page_config(
    page_title="Review Sentiment Analyzer — ANNk",
    page_icon="📊",
    layout="centered",
)

# Embedded HTML & CSS Styling (Blue & Black Theme)
HTML_STYLES = """
<style>
    .stApp {
        background: linear-gradient(160deg, #060b14 0%, #0b192c 55%, #07111e 100%);
        color: #e6f1ff;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0d2342 0%, #071324 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    }
    .hero-title {
        color: #38bdf8;
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 6px 0;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.98rem;
        margin: 0;
    }
    .result-card {
        background: #0a1628;
        border-left: 5px solid #38bdf8;
        border-top: 1px solid rgba(56, 189, 248, 0.25);
        border-right: 1px solid rgba(56, 189, 248, 0.25);
        border-bottom: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 20px 24px;
        margin-top: 16px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }
    .sentiment-badge-pos {
        display: inline-block;
        background: rgba(14, 165, 233, 0.2);
        color: #38bdf8;
        border: 1px solid #38bdf8;
        padding: 4px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1rem;
    }
    .sentiment-badge-neg {
        display: inline-block;
        background: rgba(30, 58, 138, 0.45);
        color: #93c5fd;
        border: 1px solid #60a5fa;
        padding: 4px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1rem;
    }
    .score-value {
        color: #e0f2fe;
        font-size: 1.5rem;
        font-weight: 700;
        margin-top: 10px;
    }
    .stTextArea textarea {
        background-color: #081220 !important;
        color: #e6f1ff !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
        border-radius: 10px !important;
    }
    .stButton > button {
        background: linear-gradient(90deg, #0284c7 0%, #1d4ed8 100%);
        color: #ffffff;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.4rem;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #0369a1 0%, #1e40af 100%);
    }
</style>
"""

st.markdown(HTML_STYLES, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero-banner">
        <h1 class="hero-title">ANNk Review Sentiment Analyzer</h1>
        <p class="hero-subtitle">Enter a customer or product review to compute its predicted sentiment and model score.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_ann_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find '{path}' in the working directory.")
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def get_fallback_vectorizer() -> TfidfVectorizer:
    # Fits a lightweight 10-feature TF-IDF extractor when no external vectorizer is saved.
    corpus = [
        "amazing great love awesome fantastic best product fast delivery",
        "terrible bad worst hate awful poor quality broken waste",
        "good nice helpful smooth easy reliable recommended",
        "slow disappointing frustrating issue defect return refund",
    ]
    vec = TfidfVectorizer(max_features=10)
    vec.fit(corpus)
    return vec


def text_to_ten_features(review: str, vectorizer: TfidfVectorizer) -> np.ndarray:
    vec_features = vectorizer.transform([review]).toarray().astype(np.float32)
    if vec_features.shape[1] < 10:
        padded = np.zeros((1, 10), dtype=np.float32)
        padded[:, : vec_features.shape[1]] = vec_features
        return padded
    return vec_features[:, :10]


def interpret_score(raw_score: float) -> tuple[str, str]:
    # Maps linear model output into a clean 0.0 - 1.0 sentiment score & label.
    normalized_score = float(1.0 / (1.0 + np.exp(-raw_score)))
    if normalized_score >= 0.55:
        return "Positive", "sentiment-badge-pos"
    elif normalized_score <= 0.45:
        return "Negative", "sentiment-badge-neg"
    return "Neutral", "sentiment-badge-pos"


try:
    model = load_ann_model(MODEL_PATH)
    vectorizer = get_fallback_vectorizer()
except Exception as exc:
    st.error(f"Model initialization error: {exc}")
    st.stop()

review_text = st.text_area(
    "Customer Review",
    placeholder="Type or paste a review here (e.g., 'The build quality is solid and setup took two minutes.')...",
    height=140,
)

if st.button("Analyze Sentiment"):
    cleaned = review_text.strip()
    if not cleaned:
        st.warning("Please enter a review before clicking Analyze Sentiment.")
    else:
        features = text_to_ten_features(cleaned, vectorizer)
        prediction = model.predict(features, verbose=0)
        raw_val = float(np.squeeze(prediction))
        sentiment, badge_class = interpret_score(raw_val)
        score_percent = float(1.0 / (1.0 + np.exp(-raw_val))) * 100.0

        st.markdown(
            f"""
            <div class="result-card">
                <span class="{badge_class}">{sentiment}</span>
                <div class="score-value">Sentiment Score: {score_percent:.2f}% <span style="font-size:0.95rem;color:#94a3b8;">(Raw output: {raw_val:.4f})</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
