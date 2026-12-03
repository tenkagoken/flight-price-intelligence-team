"""Shared paths, loaders and the decision rule for every page of the app."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # the saved pipeline imports src/features/build.py

MODEL_PATH = REPO_ROOT / "models" / "model.joblib"            # made by notebooks/06_model_training.ipynb
CONFIG_PATH = REPO_ROOT / "models" / "model_features.json"
METRICS_PATH = REPO_ROOT / "models" / "model_metrics.json"
DATA_PATH = REPO_ROOT / "data" / "clean" / "flights_clean.csv"
FIGURES = REPO_ROOT / "reports" / "figures"

TIMES = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
STOPS = ["zero", "one", "two_or_more"]

CSS = """
<style>
  .block-container {padding-top: 2rem; padding-bottom: 3rem;}
  .hero {padding: 1.4rem 1.7rem; border-radius: 14px; background: #102a43; color: #fff; margin-bottom: 1.2rem;}
  .hero h1 {color: #fff; margin: 0 0 .3rem 0; font-size: 2rem;}
  .hero p {color: #d9e8f0; margin: 0;}
  div[data-testid="stMetric"] {background: #fff; padding: 1rem; border-radius: 12px; border: 1px solid #e5eaf0;}
  /* keep card text dark so it stays readable when Streamlit uses its dark theme */
  div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"],
  div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {color: #102a43 !important;}
</style>
"""


def hero(title: str, subtitle: str) -> None:
    st.markdown(CSS + f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, "Model file was not found."
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as exc:  # shown to the user on the Predict page
        return None, f"Could not load model: {exc}"


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def load_flights() -> pd.DataFrame:
    cols = ["airline", "source_city", "destination_city", "departure_time", "arrival_time",
            "stops", "stops_label", "class", "duration_hours", "days_left", "price", "date"]
    df = pd.read_csv(DATA_PATH, usecols=cols, parse_dates=["date"])
    df["route"] = df["source_city"] + " → " + df["destination_city"]
    return df


def evaluate_price(current_price: float, predicted_price: float, threshold: float = 10) -> dict:
    """Compare the current price with the predicted price using a ±threshold % band."""
    if predicted_price is None or predicted_price <= 0:
        raise ValueError("Predicted price must be greater than zero.")
    if current_price <= 0:
        raise ValueError("Current ticket price must be greater than zero.")
    difference_pct = (current_price - predicted_price) / predicted_price * 100
    if difference_pct < -threshold:
        label = "CHEAP"
    elif difference_pct <= threshold:
        label = "REASONABLE"
    else:
        label = "EXPENSIVE"
    return {"label": label, "difference": current_price - predicted_price, "difference_pct": difference_pct}


# The decision each verdict leads to. Shown on the Overview and the Predict pages.
DECISIONS = {
    "CHEAP": ("Book now.",
              "The fare is clearly below what comparable flights cost. Fares rise as departure gets closer, "
              "so a low fare is unlikely to come back."),
    "REASONABLE": ("Book if the flight suits you.",
                   "The fare is in line with comparable flights. Waiting rarely helps: on average, Economy fares "
                   "rise as departure gets closer."),
    "EXPENSIVE": ("Don't book this fare yet: compare alternatives.",
                  "The fare is clearly above comparable flights. Check another airline, departure time or "
                  "number of stops (the Check a fare page lists the cheaper airlines the model expects), "
                  "or book earlier for future trips."),
}
