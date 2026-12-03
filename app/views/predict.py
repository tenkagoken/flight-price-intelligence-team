import pandas as pd
import streamlit as st

from common import (CITIES, CONFIG_PATH, DECISIONS, STOPS, TIMES, evaluate_price, hero, load_flights, load_json,
                    load_model)

hero("✈️ Check a fare", "Enter a flight and the fare you were offered. The model predicts the usual price and gives a verdict.")

model, model_error = load_model()
config = load_json(CONFIG_PATH)
feature_columns = config.get("feature_columns", ["airline", "source_city", "departure_time", "stops", "arrival_time",
                                                 "destination_city", "class", "duration", "days_left"])
cats = config.get("categories", {})
days_lo, days_hi = config.get("days_left_range", [1, 49])

with st.sidebar:
    threshold = st.slider("Reasonable-price band (± %)", min_value=5, max_value=25, value=10, step=1,
                          help="How far from the prediction a fare can be and still count as reasonable.")
    st.caption("About 65% of real fares fall within ±10% of the model's prediction and about 85% within ±20%; "
               "a wider band gives fewer false alarms.")

if model is None:
    st.error("The trained model (`models/model.joblib`) could not be loaded, so predictions are unavailable.")
    if model_error:
        st.caption(model_error)

st.subheader("1. The flight")
col1, col2, col3 = st.columns(3)
with col1:
    airline = st.selectbox("Airline", cats.get("airline", ["Air India", "Indigo", "Vistara"]))
    source_city = st.selectbox("From", CITIES)
    destination_city = st.selectbox("To", CITIES, index=1)
with col2:
    departure_time = st.selectbox("Departure time", TIMES)
    arrival_time = st.selectbox("Arrival time", TIMES)
    stops = st.selectbox("Stops", STOPS)
with col3:
    travel_class = st.selectbox("Class", ["Economy", "Business"])
    duration = st.number_input("Flight duration (hours)", min_value=0.5, max_value=50.0, value=2.5, step=0.1)
    days_left = st.number_input("Days left before departure", min_value=1, max_value=365, value=15, step=1)

if travel_class == "Business" and airline not in ("Air India", "Vistara"):
    st.warning("In the training data only Air India and Vistara sell Business class, so this prediction is less reliable.")
if days_left > days_hi:
    st.warning(f"The model was trained on flights booked {days_lo}–{days_hi} days ahead. "
               f"For {days_left} days it predicts as if it were {days_hi} days.")

st.subheader("2. The fare you were offered")
current_price = st.number_input("Current ticket price (INR ₹)", min_value=1.0, value=5000.0, step=100.0,
                                help="Must be in Indian rupees, the unit the model was trained on.")

if st.button("Check this fare", type="primary", use_container_width=True):
    if source_city == destination_city:
        st.error("From and To must be different cities.")
    elif model is None:
        st.error("Prediction is unavailable because the model could not be loaded.")
    else:
        values = {"airline": airline, "source_city": source_city, "destination_city": destination_city,
                  "departure_time": departure_time, "arrival_time": arrival_time, "stops": stops,
                  "class": travel_class, "duration": float(duration),
                  "days_left": int(min(days_left, days_hi))}  # outside the training range, use its edge
        try:
            prediction = float(model.predict(pd.DataFrame([values])[feature_columns])[0])
            if prediction <= 0:
                raise ValueError("The model returned a non-positive price.")
            result = evaluate_price(current_price, prediction, threshold)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
        else:
            st.divider()
            st.subheader("3. Verdict")
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted usual price", f"₹{prediction:,.0f}")
            m2.metric("Your fare", f"₹{current_price:,.0f}")
            m3.metric("Difference", f"₹{result['difference']:+,.0f}", f"{result['difference_pct']:+.1f}%",
                      delta_color="inverse")
            action, why = DECISIONS[result["label"]]
            box = {"CHEAP": st.success, "REASONABLE": st.info, "EXPENSIVE": st.error}[result["label"]]
            box(f"### {result['label']}: {action}\n{why}")
            st.caption(f"Rule: more than {threshold}% below the prediction = cheap; within ±{threshold}% = reasonable; "
                       f"more than {threshold}% above = expensive.")

            # Alternatives: the same trip on the other airlines that fly this route in this class.
            flights = load_flights()
            seen = flights[(flights["source_city"] == source_city) & (flights["destination_city"] == destination_city)
                           & (flights["class"] == travel_class)]
            others = sorted(set(seen["airline"]) - {airline})
            if others:
                alt_rows = pd.DataFrame([{**values, "airline": a} for a in others])
                alt_rows["predicted_price"] = model.predict(alt_rows[feature_columns]).round(0)
                cheaper = alt_rows[alt_rows["predicted_price"] < prediction].sort_values("predicted_price").head(3)
                st.subheader("Cheaper alternatives the model expects")
                if cheaper.empty:
                    st.write("No other airline on this route is expected to be cheaper for the same trip.")
                else:
                    st.dataframe(
                        cheaper[["airline", "departure_time", "stops", "predicted_price"]]
                        .rename(columns={"predicted_price": "predicted price (₹)"}),
                        hide_index=True, use_container_width=True)
                st.caption("Same route, class, times, stops, duration and days left; only the airline changes.")
            st.warning("This is an estimate from 2022 Indian domestic fares, not a live quotation or a guarantee of "
                       "future prices.")
