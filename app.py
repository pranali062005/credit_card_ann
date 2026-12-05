import os
import pickle
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL_PATH = "annk.pkl"

st.set_page_config(
    page_title="Review Sentiment Predictor — ANNk",
    page_icon="🧠",
    layout="wide",
)

# Embedded HTML & CSS Styling matching the dark navy/blue dashboard layout
EMBEDDED_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    .stApp {
        background: radial-gradient(circle at 50% 0%, #15224b 0%, #090e1e 55%, #050812 100%);
        color: #e2e8f0;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }
    .dash-header {
        text-align: center;
        margin-bottom: 28px;
    }
    .dash-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #1ec8e8;
        letter-spacing: -0.02em;
        margin: 0 0 8px 0;
    }
    .dash-subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin: 0 auto;
        max-width: 640px;
        line-height: 1.5;
    }
    .section-heading {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.15rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 18px;
    }
    .section-bar {
        width: 4px;
        height: 20px;
        border-radius: 999px;
        background: #22d3ee;
        display: inline-block;
    }
    .pred-screen {
        background: linear-gradient(180deg, #273469 0%, #1a2347 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 22px 18px;
        text-align: center;
        margin-bottom: 18px;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.08);
    }
    .pred-label-top {
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #94a3b8;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .pred-main-val {
        font-size: 1.65rem;
        font-weight: 800;
        color: #38bdf8;
        margin: 4px 0;
    }
    .pred-sub-val {
        font-size: 0.75rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #8a99b5;
        margin-top: 8px;
    }
    .nn-card {
        background: #0d1326;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 14px 10px 8px 10px;
        margin-bottom: 14px;
    }
    .stats-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
    }
    .stat-pill {
        background: #0d1326;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 10px 8px;
        text-align: center;
    }
    .stat-num {
        color: #22d3ee;
        font-weight: 800;
        font-size: 1.05rem;
    }
    .stat-lbl {
        color: #64748b;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 2px;
    }
    /* Card containers via Streamlit vertical block styling */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(16, 23, 46, 0.88) !important;
        border: 1px solid rgba(99, 125, 185, 0.2) !important;
        border-radius: 18px !important;
        padding: 20px 22px !important;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45) !important;
    }
    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextArea"] textarea {
        background-color: #0b1021 !important;
        color: #f1f5f9 !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        border-radius: 8px !important;
    }
    div[data-testid="stSelectbox"] > div > div {
        background-color: #0b1021 !important;
        color: #f1f5f9 !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        border-radius: 8px !important;
    }
    div.stButton > button {
        background: linear-gradient(90deg, #06b6d4 0%, #2563eb 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.2rem !important;
        width: 100% !important;
        margin-top: 8px !important;
    }
</style>
"""


def build_nn_svg(active: bool) -> str:
    """Renders an SVG neural network diagram matching ANNk's layers (10 -> 8 -> 15 -> 20 -> 1)."""
    stroke_col = "#38bdf8" if active else "#4c6394"
    fill_col = "#1d4ed8" if active else "#111933"
    layers = [
        (36, 10),
        (106, 8),
        (176, 12),
        (246, 12),
        (312, 1),
    ]
    lines = []
    for idx in range(len(layers) - 1):
        x1, n1 = layers[idx]
        x2, n2 = layers[idx + 1]
        y1_list = np.linspace(18, 172, n1)
        y2_list = np.linspace(18, 172, n2)
        for y1 in y1_list:
            for y2 in y2_list:
                lines.append(
                    f'<line x1="{x1}" y1="{y1:.1f}" x2="{x2}" y2="{y2:.1f}" '
                    f'stroke="{stroke_col}" stroke-opacity="0.28" stroke-width="0.9"/>'
                )
    nodes = []
    for x, n in layers:
        for y in np.linspace(18, 172, n):
            nodes.append(
                f'<circle cx="{x}" cy="{y:.1f}" r="4.2" fill="{fill_col}" '
                f'stroke="{stroke_col}" stroke-width="1.5"/>'
            )
    return f"""
    <div class="nn-card">
        <svg viewBox="0 0 350 190" width="100%" height="175" xmlns="http://www.w3.org/2000/svg">
            {''.join(lines)}
            {''.join(nodes)}
        </svg>
    </div>
    """


@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file '{path}' not found.")
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def get_vectorizer() -> TfidfVectorizer:
    sample_docs = [
        "amazing great love awesome fantastic best product fast delivery",
        "terrible bad worst hate awful poor quality broken waste",
        "good nice helpful smooth easy reliable recommended",
        "slow disappointing frustrating issue defect return refund",
    ]
    vec = TfidfVectorizer(max_features=10)
    vec.fit(sample_docs)
    return vec


def review_to_features(text: str, vec: TfidfVectorizer) -> np.ndarray:
    arr = vec.transform([text]).toarray().astype(np.float32)
    if arr.shape[1] < 10:
        arr = np.pad(arr, ((0, 0), (0, 10 - arr.shape[1])))
    return arr[:, :10]


def score_review(raw_val: float) -> tuple[str, float]:
    prob = float(1.0 / (1.0 + np.exp(-raw_val)))
    if prob >= 0.55:
        label = "POSITIVE"
    elif prob <= 0.45:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"
    return label, prob * 100.0


st.markdown(EMBEDDED_CSS, unsafe_allow_html=True)

# Top Header HTML
st.markdown(
    """
    <div class="dash-header">
        <h1 class="dash-title">Review Sentiment Predictor</h1>
        <p class="dash-subtitle">Enter a customer review and optional signal features—the trained ANNk neural network estimates sentiment and score instantly.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model(MODEL_PATH)
    vectorizer = get_vectorizer()
except Exception as err:
    st.error(f"Error loading {MODEL_PATH}: {err}")
    st.stop()

if "last_result" not in st.session_state:
    st.session_state.last_result = None

left_col, right_col = st.columns([1.45, 1], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown(
            '<div class="section-heading"><span class="section-bar"></span>Input Features</div>',
            unsafe_allow_html=True,
        )

        review_input = st.text_area(
            "Customer Review Text",
            value="Great quality product, works smoothly and arrived ahead of schedule.",
            height=90,
        )

        f1, f2 = st.columns(2)
        with f1:
            rating_stars = st.number_input("Rating (1–5 stars)", min_value=1.0, max_value=5.0, value=4.5, step=0.5)
            helpful_votes = st.number_input("Helpful Votes", min_value=0, max_value=10000, value=12, step=1)
            verified_purchase = st.selectbox("Verified Purchase", ["Yes", "No"], index=0)
            review_tone = st.selectbox("Detected Tone", ["Positive", "Neutral", "Negative"], index=0)
        with f2:
            word_count = st.number_input("Word Count", min_value=1, max_value=5000, value=11, step=1)
            exclamation_cnt = st.number_input("Exclamation Marks", min_value=0, max_value=100, value=1, step=1)
            channel = st.selectbox("Source Channel", ["Web", "Mobile App", "Store Kiosk"], index=0)
            sentiment_hint = st.selectbox("Aspect Focus", ["Quality", "Price", "Delivery", "Support"], index=0)

        quick_csv = st.text_input(
            "Or paste 10 numeric feature values (comma separated):",
            placeholder="0.45, 0.12, 0.80, 0.31, 0.05, 0.62, 0.19, 0.44, 0.27, 0.50",
        )

        predict_clicked = st.button("Predict Sentiment & Score")

if predict_clicked:
    clean_review = review_input.strip()
    if not clean_review and not quick_csv.strip():
        st.warning("Please enter a review or 10 comma-separated numbers.")
    else:
        if quick_csv.strip():
            try:
                parsed = [float(x.strip()) for x in quick_csv.split(",") if x.strip()]
                if len(parsed) != 10:
                    st.error(f"Expected 10 comma-separated values, got {len(parsed)}. Using review text instead.")
                    feats = review_to_features(clean_review or "neutral", vectorizer)
                else:
                    feats = np.array([parsed], dtype=np.float32)
            except ValueError:
                st.error("Could not parse comma-separated numbers. Using review text instead.")
                feats = review_to_features(clean_review or "neutral", vectorizer)
        else:
            base_feats = review_to_features(clean_review, vectorizer)
            aux = np.array(
                [[
                    rating_stars / 5.0,
                    min(helpful_votes / 100.0, 1.0),
                    1.0 if verified_purchase == "Yes" else 0.0,
                    min(word_count / 200.0, 1.0),
                    min(exclamation_cnt / 10.0, 1.0),
                ]],
                dtype=np.float32,
            )
            feats = np.concatenate([base_feats[:, :5], aux], axis=1)

        raw_pred = float(np.squeeze(model.predict(feats, verbose=0)))
        sentiment_label, score_pct = score_review(raw_pred)
        st.session_state.last_result = {
            "sentiment": sentiment_label,
            "score": score_pct,
            "raw": raw_pred,
        }

with right_col:
    with st.container(border=True):
        st.markdown(
            '<div class="section-heading"><span class="section-bar"></span>Prediction</div>',
            unsafe_allow_html=True,
        )

        res = st.session_state.last_result
        if res is None:
            screen_html = """
            <div class="pred-screen">
                <div class="pred-label-top">PREDICTED SENTIMENT</div>
                <div class="pred-main-val">—</div>
                <div class="pred-sub-val">AWAITING INPUT</div>
            </div>
            """
            nn_svg = build_nn_svg(active=False)
        else:
            screen_html = f"""
            <div class="pred-screen">
                <div class="pred-label-top">PREDICTED SENTIMENT</div>
                <div class="pred-main-val">{res["sentiment"]} ({res["score"]:.2f}%)</div>
                <div class="pred-sub-val">SCORE: {res["score"]:.2f} / 100 • RAW: {res["raw"]:.4f}</div>
            </div>
            """
            nn_svg = build_nn_svg(active=True)

        st.markdown(screen_html, unsafe_allow_html=True)
        st.markdown(nn_svg, unsafe_allow_html=True)

        st.markdown(
            """
            <div class="stats-row">
                <div class="stat-pill">
                    <div class="stat-num">10</div>
                    <div class="stat-lbl">INPUTS</div>
                </div>
                <div class="stat-pill">
                    <div class="stat-num">3</div>
                    <div class="stat-lbl">HIDDEN</div>
                </div>
                <div class="stat-pill">
                    <div class="stat-num">43</div>
                    <div class="stat-lbl">NEURONS</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
