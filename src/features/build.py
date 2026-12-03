"""Feature engineering shared by the notebooks, the model pipeline and the app.

Two things live here:
1. `mohamed_feature_table(clean)` rebuilds data/feature_engineering/flights_feature_engineering.csv
   exactly, with every category code written down in ENCODINGS.
2. `FlightFeatures`, a scikit-learn transformer used inside models/model.joblib. It takes the
   raw columns the Streamlit app sends and adds the route and Aviationstack route features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
TIME_SLOTS = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
STOPS = {"zero": 0, "one": 1, "two_or_more": 2}

# The category codes used in flights_feature_engineering.csv
ENCODINGS = {
    "airline": {"Air India": 0, "Vistara": 1, "AirAsia": 2, "GO FIRST": 3, "Indigo": 4,
                "SpiceJet": 5, "StarAir": 6, "Trujet": 7},
    "source_city": {c: i for i, c in enumerate(CITIES)},
    "destination_city": {c: i for i, c in enumerate(CITIES)},
    "departure_time": {t: i for i, t in enumerate(TIME_SLOTS)},
    "arrival_time": {t: i for i, t in enumerate(TIME_SLOTS)},
    "class": {"Economy": 0, "Business": 1},
}

# The raw columns the app sends, and that model.joblib expects
APP_COLUMNS = ["airline", "source_city", "destination_city", "departure_time", "arrival_time",
               "stops", "class", "duration", "days_left"]


def _minutes(hhmm: pd.Series) -> pd.Series:
    return hhmm.str[:2].astype(int) * 60 + hhmm.str[3:].astype(int)


def mohamed_feature_table(clean: pd.DataFrame) -> pd.DataFrame:
    """Rebuild flights_feature_engineering.csv from data/clean/flights_clean.csv."""
    date = pd.to_datetime(clean["date"])
    out = pd.DataFrame({"days_left": clean["days_left"]})
    for col in ["airline", "source_city", "destination_city", "departure_time", "arrival_time"]:
        out[col] = clean[col].map(ENCODINGS[col])
    out["arrival_day_offset"] = clean["arrival_day_offset"]
    out["stops"] = clean["stops"]
    out["duration_minutes"] = clean["duration_minutes"]
    out["duration_hours"] = clean["duration_hours"]
    out["class"] = clean["class"].map(ENCODINGS["class"])
    out["price"] = clean["price"]
    out["is_price_outlier"] = clean["is_price_outlier"].astype(int)
    out["is_duration_outlier"] = clean["is_duration_outlier"].astype(int)
    out["has_via"] = clean["via"].notna().astype(int)
    out["dep_minutes"] = _minutes(clean["dep_time_hhmm"])
    out["arr_minutes"] = _minutes(clean["arr_time_hhmm"])
    for p in ["dep", "arr"]:
        angle = 2 * np.pi * out[f"{p}_minutes"] / 1440      # clock time as a circle
        out[f"{p}_sin"], out[f"{p}_cos"] = np.sin(angle), np.cos(angle)
    out["day_of_week"] = date.dt.day_of_week
    out["month"] = date.dt.month
    out["day"] = date.dt.day
    return out


def app_frame(clean: pd.DataFrame) -> pd.DataFrame:
    """Turn the cleaned Kaggle table into the app's column names and values."""
    return pd.DataFrame({
        "airline": clean["airline"], "source_city": clean["source_city"],
        "destination_city": clean["destination_city"], "departure_time": clean["departure_time"],
        "arrival_time": clean["arrival_time"], "stops": clean["stops_label"],
        "class": clean["class"], "duration": clean["duration_hours"], "days_left": clean["days_left"],
    })


def route_features_from_api(api_clean: pd.DataFrame) -> pd.DataFrame:
    """One row per route from the Aviationstack flights (passenger flights only)."""
    p = api_clean[api_clean["is_passenger_flight"]].copy()
    p["route"] = p["source_city"] + "-" + p["destination_city"]
    days = p["flight_date"].nunique()
    g = p.groupby("route")
    return pd.DataFrame({
        "api_flights_per_day": g.size() / days,
        "api_airlines": g["airline"].nunique(),
        "api_median_delay_min": g["departure_delay_min"].median(),
        "api_cancel_rate": g["is_cancelled"].mean(),
        "api_sched_duration_h": g["duration_hours"].median(),
    }).reset_index()


class FlightFeatures(TransformerMixin, BaseEstimator):
    """Add numeric stops, the route and the Aviationstack route features (left join on route)."""

    def __init__(self, route_table: pd.DataFrame | None = None):
        self.route_table = route_table

    def fit(self, X, y=None):
        self.api_cols_ = [] if self.route_table is None else [c for c in self.route_table.columns if c != "route"]
        if self.route_table is not None:
            self.api_medians_ = self.route_table[self.api_cols_].median()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        Z = X.copy()
        stops = Z["stops"]
        Z["stops"] = (stops if pd.api.types.is_numeric_dtype(stops) else stops.map(STOPS)).astype(float)
        Z["duration"] = pd.to_numeric(Z["duration"], errors="coerce")
        Z["days_left"] = pd.to_numeric(Z["days_left"], errors="coerce")
        Z["route"] = Z["source_city"].astype(str) + "-" + Z["destination_city"].astype(str)
        if self.route_table is not None:
            Z = Z.merge(self.route_table, on="route", how="left")
            Z[self.api_cols_] = Z[self.api_cols_].fillna(self.api_medians_)   # route not seen by the API
        return Z

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + ["route"] + self.api_cols_, dtype=object)
