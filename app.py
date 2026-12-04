import json

import pandas as pd
import streamlit as st
import yfinance as yf
from xgboost import XGBClassifier

from src.features import make_features

st.set_page_config(page_title="BTC Next-Day Direction", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 3rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model("models/xgb.json")
    with open("models/features.json") as f:
        feats = json.load(f)
    return model, feats


@st.cache_data(ttl=3600)
def load_data():
    df = yf.download("BTC-USD", period="1y", auto_adjust=True)
    df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    return df[df.index.normalize() < today]


model, feats = load_model()
df = load_data()

latest = make_features(df)[feats].dropna().iloc[[-1]]
prob_up = model.predict_proba(latest)[0, 1]

left, right = st.columns([1, 2], gap="large")

with left:
    st.title("Bitcoin Next-Day Direction (educational demo)")
    st.metric(
        f"Probability BTC closes higher on the day after {latest.index[-1].date()}",
        f"{prob_up:.1%}",
    )
    st.warning(
        "On the test period (Feb 2025 to Dec 2026) this model did not beat simple baselines "
        "or buy-and-hold after fees. Treat this as a demo of the method, not as a trading signal. "
        "Not financial advice."
    )

with right:
    st.subheader("BTC-USD closing price (last year)")
    st.line_chart(df["Close"], height=450)