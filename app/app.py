import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))  # the saved pipeline uses src/features/build.py
MODEL_PATH = REPO_ROOT / "models" / "model.joblib"          # made by notebooks/06_model_training.ipynb
CONFIG_PATH = REPO_ROOT / "models" / "model_features.json"

st.set_page_config(
    page_title="Flight Price Intelligence",
    page_icon="✈️",
    layout="wide",
)

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    .hero {
        padding: 1.5rem 1.8rem; border-radius: 18px;
        background: linear-gradient(120deg, #102a43, #176b87);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin-bottom: .25rem;}
    .hero p {color: #e6f4f7; margin-bottom: 0;}
    div[data-testid="stMetric"] {
        background: white; padding: 1rem; border-radius: 12px;
        border: 1px solid #e5eaf0;
    }
    /* keep card text dark so it stays readable when Streamlit uses its dark theme */
    div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {color: #102a43 !important;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, "Model file was not found."
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as exc:
        return None, f"Could not load model: {exc}"

def load_feature_config():
    """Optional JSON: {\"feature_columns\": [...]} matching the training pipeline."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {
        "feature_columns": [
            "airline", "source_city", "departure_time", "stops",
            "arrival_time", "destination_city", "class",
            "duration", "days_left"
        ]
    }

def make_model_input(values, model, feature_columns):
    """Create one-row input. The saved model should include preprocessing."""
    row = {key: values.get(key) for key in feature_columns}
    frame = pd.DataFrame([row])
    return frame

def evaluate_price(current_price, predicted_price, threshold=10):
    """Compare current price with predicted price using a percentage band."""
    if predicted_price is None or predicted_price <= 0:
        raise ValueError("Predicted price must be greater than zero.")
    if current_price <= 0:
        raise ValueError("Current ticket price must be greater than zero.")

    difference_pct = ((current_price - predicted_price) / predicted_price) * 100

    if difference_pct < -threshold:
        label = "CHEAP"
        explanation = "The current ticket price is meaningfully below the model estimate."
        color = "success"
    elif difference_pct <= threshold:
        label = "REASONABLE"
        explanation = "The current ticket price is within the selected comparison range."
        color = "info"
    else:
        label = "EXPENSIVE"
        explanation = "The current ticket price is meaningfully above the model estimate."
        color = "error"

    return {
        "label": label,
        "difference": current_price - predicted_price,
        "difference_pct": difference_pct,
        "explanation": explanation,
        "color": color,
    }

st.markdown("""
<div class="hero">
  <h1>✈️ Flight Price Intelligence System</h1>
  <p>Estimate a flight ticket price and compare it with the current market offer.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("About the project")
    st.write(
        "A regression-based decision-support application. "
        "It compares a model-estimated ticket price with a current price "
        "entered by the user."
    )
    st.caption("Historical training source: Kaggle Flight Price Prediction dataset.")
    st.divider()
    threshold = st.slider(
        "Reasonable-price tolerance (%)",
        min_value=5, max_value=25, value=10, step=1,
        help="A configurable decision threshold, not a guarantee of market value."
    )
    st.caption("The default ±10% threshold is a project rule and should be validated.")

model, model_error = load_model()
config = load_feature_config()
feature_columns = config.get("feature_columns", [])

if model is None:
    st.warning(
        "The trained model is not installed yet. Add the final trained pipeline "
        "as `models/model.joblib` before submitting a live prediction demo."
    )
    if model_error:
        st.caption(model_error)
else:
    st.success("Trained model loaded successfully.")

st.subheader("1. Enter flight details")
st.caption("Use the same categories and units used when preparing the training dataset.")

# Choices come from the training data (models/model_features.json), so the app can
# only send categories the model has seen.
cats = config.get("categories", {})
TIMES = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
days_lo, days_hi = config.get("days_left_range", [1, 49])

col1, col2, col3 = st.columns(3)
with col1:
    airline = st.selectbox("Airline", cats.get("airline", ["Air India", "Indigo", "Vistara"]))
    source_city = st.selectbox("Source city", CITIES)
    destination_city = st.selectbox("Destination city", CITIES, index=1)
with col2:
    departure_time = st.selectbox("Departure time", TIMES)
    arrival_time = st.selectbox("Arrival time", TIMES)
    stops = st.selectbox("Number of stops", ["zero", "one", "two_or_more"])
with col3:
    travel_class = st.selectbox("Class", ["Economy", "Business"])
    duration = st.number_input("Flight duration (hours)", min_value=0.5, max_value=50.0, value=2.5, step=0.1)
    days_left = st.number_input("Days left before departure", min_value=1, max_value=365, value=15, step=1)

if travel_class == "Business" and airline not in ("Air India", "Vistara"):
    st.warning("In the training data only Air India and Vistara sell Business class, "
               "so this prediction is less reliable.")
if days_left > days_hi:
    st.warning(f"The model was trained on flights booked {days_lo}–{days_hi} days ahead. "
               f"For {days_left} days it predicts as if it were {days_hi} days.")

st.subheader("2. Compare with the current ticket price")
current_price = st.number_input(
    "Current ticket price (INR ₹)",
    min_value=1.0, value=5000.0, step=100.0,
    help="Enter the observed offer price. Ensure it uses the same currency as the training target."
)

predict_clicked = st.button("Predict and evaluate price", type="primary", use_container_width=True)

if predict_clicked:
    if source_city == destination_city:
        st.error("Source city and destination city must be different.")
    elif model is None:
        st.error("Prediction is unavailable because `models/model.joblib` has not been added.")
    else:
        values = {
            "airline": airline,
            "source_city": source_city,
            "destination_city": destination_city,
            "departure_time": departure_time,
            "arrival_time": arrival_time,
            "stops": stops,
            "class": travel_class,
            "duration": float(duration),
            "days_left": int(min(days_left, days_hi)),  # outside the training range, use its edge
        }

        try:
            model_input = make_model_input(values, model, feature_columns)
            prediction = float(model.predict(model_input)[0])
            if prediction <= 0:
                raise ValueError("The model returned a non-positive price.")

            result = evaluate_price(current_price, prediction, threshold)
            st.divider()
            st.subheader("3. Price intelligence result")

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted price", f"₹{prediction:,.0f}")
            m2.metric("Current price", f"₹{current_price:,.0f}")
            m3.metric("Difference", f"₹{result['difference']:+,.0f}",
                      f"{result['difference_pct']:+.1f}%")

            if result["label"] == "CHEAP":
                st.success(f"### {result['label']} — The offer looks relatively low")
            elif result["label"] == "REASONABLE":
                st.info(f"### {result['label']} — The offer is near the model estimate")
            else:
                st.error(f"### {result['label']} — The offer looks relatively high")

            st.write(result["explanation"])
            st.caption(
                f"Decision rule: below -{threshold}% = Cheap; "
                f"within ±{threshold}% = Reasonable; above +{threshold}% = Expensive."
            )
            st.warning(
                "This is an estimate based on the trained dataset and model. "
                "It is not a guaranteed future price or a live fare quotation."
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info(
                "Check that the saved model is a complete preprocessing + prediction "
                "pipeline and that its input column names/categories match this app."
            )

st.divider()
st.subheader("How to interpret the result")
st.write(
    "The application calculates the percentage difference between the current "
    "ticket price and the model-predicted price. The result is classified using "
    "the tolerance selected in the sidebar."
)
st.caption(
    "Project note: I Know The Pilot deals and Aviationstack data are not fetched "
    "automatically by this interface. They must be cleaned and integrated by the "
    "team before they can be displayed as live external data."
)
