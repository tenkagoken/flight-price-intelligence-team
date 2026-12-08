"""Build the SQLite database from the cleaned CSVs.

Run from the repo root:  python -m src.db.build_db
Output: data/db/flights.db (git-ignored; rebuilt in a few seconds).
"""
from pathlib import Path
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("schema.sql")
DB_PATH = ROOT / "data" / "db" / "flights.db"

KAGGLE = ROOT / "data" / "clean" / "flights_clean.csv"
API = ROOT / "data" / "external" / "aviationstack" / "flights_clean.csv"
DEALS = ROOT / "data" / "external" / "scraped" / "iktp_deals_clean.csv"
ROUTE_FEATURES = ROOT / "data" / "feature_engineering" / "route_features_api.csv"

CITY_IATA = {"Bangalore": "BLR", "Chennai": "MAA", "Delhi": "DEL",
             "Hyderabad": "HYD", "Kolkata": "CCU", "Mumbai": "BOM"}
CARGO = {"Blue Dart Aviation", "Quikjet Cargo Airlines"}


def build(db_path: Path = DB_PATH) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    kaggle = pd.read_csv(KAGGLE)
    api = pd.read_csv(API)
    deals = pd.read_csv(DEALS)
    route_feat = pd.read_csv(ROUTE_FEATURES)

    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA.read_text(encoding="utf-8"))

    # city
    cities = pd.DataFrame({"name": sorted(CITY_IATA)})
    cities["city_id"] = range(1, len(cities) + 1)
    cities["iata_code"] = cities["name"].map(CITY_IATA)
    cities[["city_id", "name", "iata_code"]].to_sql("city", con, if_exists="append", index=False)
    city_id = dict(zip(cities["name"], cities["city_id"]))

    # airline: union of both sources; IATA code from the Kaggle flight number, else the API
    iata = kaggle.assign(code=kaggle["flight"].str.split("-").str[0]).groupby("airline")["code"].first().to_dict()
    api_codes = api.dropna(subset=["operating_airline_iata"]).groupby("airline")["operating_airline_iata"]
    for name, codes in api_codes:
        iata.setdefault(name, codes.mode().iloc[0])
    airlines = pd.DataFrame({"name": sorted(set(kaggle["airline"]) | set(api["airline"]))})
    airlines["airline_id"] = range(1, len(airlines) + 1)
    airlines["iata_code"] = airlines["name"].map(iata)
    airlines["is_cargo"] = airlines["name"].isin(CARGO).astype(int)
    airlines[["airline_id", "name", "iata_code", "is_cargo"]].to_sql("airline", con, if_exists="append", index=False)
    airline_id = dict(zip(airlines["name"], airlines["airline_id"]))

    # route: every ordered pair of the 6 cities (30 routes)
    pairs = [(s, d) for s in sorted(CITY_IATA) for d in sorted(CITY_IATA) if s != d]
    routes = pd.DataFrame(pairs, columns=["src", "dst"])
    routes["route_id"] = range(1, len(routes) + 1)
    routes["source_city_id"] = routes["src"].map(city_id)
    routes["destination_city_id"] = routes["dst"].map(city_id)
    routes["name"] = routes["src"] + "-" + routes["dst"]
    routes[["route_id", "source_city_id", "destination_city_id", "name"]].to_sql("route", con, if_exists="append", index=False)
    route_id = dict(zip(routes["name"], routes["route_id"]))

    def route_of(df):
        names = df["source_city"] + "-" + df["destination_city"]
        missing = set(names) - set(route_id)
        assert not missing, f"unknown routes: {missing}"
        return names.map(route_id)

    # route_api_features
    rf = route_feat.rename(columns=lambda c: c.replace("api_", ""))
    rf["route_id"] = rf.pop("route").map(route_id)
    rf[["route_id", "flights_per_day", "airlines", "median_delay_min",
                                                 "cancel_rate", "sched_duration_h"]].to_sql(
        "route_api_features", con, if_exists="append", index=False)

    # fare (Kaggle)
    fare = pd.DataFrame({
        "flight_date": kaggle["date"], "days_left": kaggle["days_left"],
        "airline_id": kaggle["airline"].map(airline_id), "flight_no": kaggle["flight"],
        "route_id": route_of(kaggle),
        "dep_time_hhmm": kaggle["dep_time_hhmm"], "departure_time": kaggle["departure_time"],
        "arr_time_hhmm": kaggle["arr_time_hhmm"], "arrival_time": kaggle["arrival_time"],
        "arrival_day_offset": kaggle["arrival_day_offset"], "stops": kaggle["stops"], "via": kaggle["via"],
        "duration_minutes": kaggle["duration_minutes"], "travel_class": kaggle["class"],
        "price_inr": kaggle["price"],
        "is_price_outlier": kaggle["is_price_outlier"].astype(int),
        "is_duration_outlier": kaggle["is_duration_outlier"].astype(int),
    })
    fare.to_sql("fare", con, if_exists="append", index=False, chunksize=20000)

    # api_flight (Aviationstack)
    api_rows = pd.DataFrame({
        "flight_date": api["flight_date"], "airline_id": api["airline"].map(airline_id),
        "flight_no": api["flight"], "route_id": route_of(api),
        "departure_scheduled": api["departure_scheduled"], "arrival_scheduled": api["arrival_scheduled"],
        "departure_actual": api["departure_actual"], "arrival_actual": api["arrival_actual"],
        "flight_status": api["flight_status"], "is_cancelled": api["is_cancelled"].astype(int),
        "departure_delay_min": api["departure_delay_min"], "arrival_delay_min": api["arrival_delay_min"],
        "duration_minutes": api["duration_minutes"],
        "is_passenger_flight": api["is_passenger_flight"].astype(int),
        "operating_iata": api["operating_airline_iata"], "n_listings": api["n_listings"],
        "pulled_at_utc": api["pulled_at_utc"],
    })
    api_rows.to_sql("api_flight", con, if_exists="append", index=False)

    # scraped_deal
    deals_rows = deals.rename(columns={"destination_url": "url"})[
        ["destination", "destination_country", "origin", "origin_region", "price_usd", "trip_type", "airlines",
         "published", "is_expired", "title", "url", "scraped_at_utc"]].copy()
    deals_rows["is_expired"] = deals_rows["is_expired"].astype(int)
    deals_rows.to_sql("scraped_deal", con, if_exists="append", index=False)

    con.commit()
    bad = con.execute("PRAGMA foreign_key_check").fetchall()
    assert not bad, f"foreign key violations: {bad[:5]}"
    con.execute("VACUUM")
    con.close()
    return db_path


if __name__ == "__main__":
    path = build()
    with sqlite3.connect(path) as c:
        for t in ["city", "airline", "route", "route_api_features", "fare", "api_flight", "scraped_deal",
                  "prediction_log"]:
            print(f"{t:20s} {c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>8,}")
    print(f"built {path} ({path.stat().st_size / 1e6:.1f} MB)")
