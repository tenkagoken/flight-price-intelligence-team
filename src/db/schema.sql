-- Flight Price Intelligence: database schema (SQLite)
-- Build it with:  python -m src.db.build_db   ->  data/db/flights.db
--
-- Lookup tables (city, airline, route) are shared by the three data sources,
-- so the Kaggle fares, the Aviationstack flights and the route features all
-- point at the same route_id and airline_id.

PRAGMA foreign_keys = ON;

DROP VIEW  IF EXISTS v_fare;
DROP TABLE IF EXISTS prediction_log;
DROP TABLE IF EXISTS scraped_deal;
DROP TABLE IF EXISTS api_flight;
DROP TABLE IF EXISTS fare;
DROP TABLE IF EXISTS route_api_features;
DROP TABLE IF EXISTS route;
DROP TABLE IF EXISTS airline;
DROP TABLE IF EXISTS city;

-- ---------------------------------------------------------------- lookups
CREATE TABLE city (
    city_id     INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,          -- 'Delhi'
    iata_code   TEXT NOT NULL UNIQUE           -- 'DEL'
);

CREATE TABLE airline (
    airline_id  INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,          -- 'Air India'
    iata_code   TEXT,                          -- 'AI' (NULL when unknown)
    is_cargo    INTEGER NOT NULL DEFAULT 0 CHECK (is_cargo IN (0, 1))
);

CREATE TABLE route (
    route_id             INTEGER PRIMARY KEY,
    source_city_id       INTEGER NOT NULL REFERENCES city(city_id),
    destination_city_id  INTEGER NOT NULL REFERENCES city(city_id),
    name                 TEXT NOT NULL UNIQUE, -- 'Delhi-Mumbai', the model's `route` feature
    CHECK (source_city_id <> destination_city_id),
    UNIQUE (source_city_id, destination_city_id)
);

-- One row per route: the external features the model joins on `route`.
CREATE TABLE route_api_features (
    route_id          INTEGER PRIMARY KEY REFERENCES route(route_id),
    flights_per_day   REAL NOT NULL,
    airlines          INTEGER NOT NULL,
    median_delay_min  REAL,
    cancel_rate       REAL NOT NULL CHECK (cancel_rate BETWEEN 0 AND 1),
    sched_duration_h  REAL NOT NULL
);

-- ---------------------------------------------------------------- facts
-- Kaggle: one row per priced booking (the training data).
CREATE TABLE fare (
    fare_id              INTEGER PRIMARY KEY,
    flight_date          TEXT NOT NULL,        -- ISO date, 2022-02-11 .. 2022-03-31
    days_left            INTEGER NOT NULL CHECK (days_left BETWEEN 1 AND 49),
    airline_id           INTEGER NOT NULL REFERENCES airline(airline_id),
    flight_no            TEXT NOT NULL,
    route_id             INTEGER NOT NULL REFERENCES route(route_id),
    dep_time_hhmm        TEXT NOT NULL,
    departure_time       TEXT NOT NULL CHECK (departure_time IN
                           ('Early_Morning','Morning','Afternoon','Evening','Night','Late_Night')),
    arr_time_hhmm        TEXT NOT NULL,
    arrival_time         TEXT NOT NULL CHECK (arrival_time IN
                           ('Early_Morning','Morning','Afternoon','Evening','Night','Late_Night')),
    arrival_day_offset   INTEGER NOT NULL CHECK (arrival_day_offset >= 0),
    stops                INTEGER NOT NULL CHECK (stops IN (0, 1, 2)),   -- 2 = two or more
    via                  TEXT,                 -- layover city; NULL by design or MAR (see notebook 01)
    duration_minutes     INTEGER NOT NULL CHECK (duration_minutes > 0),
    travel_class         TEXT NOT NULL CHECK (travel_class IN ('Economy','Business')),
    price_inr            INTEGER NOT NULL CHECK (price_inr > 0),
    is_price_outlier     INTEGER NOT NULL CHECK (is_price_outlier IN (0, 1)),
    is_duration_outlier  INTEGER NOT NULL CHECK (is_duration_outlier IN (0, 1))
);
CREATE INDEX ix_fare_route_class_days ON fare(route_id, travel_class, days_left);
CREATE INDEX ix_fare_airline          ON fare(airline_id);

-- Aviationstack: one row per real (operating) flight, Nov 2026 snapshot.
CREATE TABLE api_flight (
    api_flight_id        INTEGER PRIMARY KEY,
    flight_date          TEXT NOT NULL,
    airline_id           INTEGER NOT NULL REFERENCES airline(airline_id),
    flight_no            TEXT NOT NULL,
    route_id             INTEGER NOT NULL REFERENCES route(route_id),
    departure_scheduled  TEXT NOT NULL,
    arrival_scheduled    TEXT NOT NULL,
    departure_actual     TEXT,                 -- NULL until the flight leaves (MAR on status)
    arrival_actual       TEXT,
    flight_status        TEXT NOT NULL CHECK (flight_status IN
                           ('scheduled','active','landed','cancelled','unknown')),
    is_cancelled         INTEGER NOT NULL CHECK (is_cancelled IN (0, 1)),
    departure_delay_min  REAL,                 -- MAR / MCAR, see notebook 02
    arrival_delay_min    REAL,
    duration_minutes     INTEGER NOT NULL,
    is_passenger_flight  INTEGER NOT NULL CHECK (is_passenger_flight IN (0, 1)),
    operating_iata       TEXT,
    n_listings           INTEGER NOT NULL CHECK (n_listings >= 1),   -- codeshares merged into this row
    pulled_at_utc        TEXT NOT NULL
);
CREATE INDEX ix_api_flight_route ON api_flight(route_id);

-- I Know The Pilot: scraped deals (US market, USD). Kept apart: no shared keys.
CREATE TABLE scraped_deal (
    deal_id              INTEGER PRIMARY KEY,
    destination          TEXT NOT NULL,
    destination_country  TEXT,
    origin               TEXT,
    origin_region        TEXT,
    price_usd            INTEGER NOT NULL CHECK (price_usd > 0),
    trip_type            TEXT,
    airlines             TEXT,
    published            TEXT,
    is_expired           INTEGER NOT NULL CHECK (is_expired IN (0, 1)),
    title                TEXT NOT NULL,
    url                  TEXT NOT NULL,
    scraped_at_utc       TEXT NOT NULL
);

-- Website: one row per fare check. Designed for a production deployment;
-- the free Streamlit host has no persistent disk, so the demo leaves it empty.
CREATE TABLE prediction_log (
    prediction_id     INTEGER PRIMARY KEY,
    created_at_utc    TEXT NOT NULL DEFAULT (datetime('now')),
    airline_id        INTEGER NOT NULL REFERENCES airline(airline_id),
    route_id          INTEGER NOT NULL REFERENCES route(route_id),
    travel_class      TEXT NOT NULL CHECK (travel_class IN ('Economy','Business')),
    days_left         INTEGER NOT NULL,
    offered_price     REAL NOT NULL CHECK (offered_price > 0),
    predicted_price   REAL NOT NULL CHECK (predicted_price > 0),
    difference_pct    REAL NOT NULL,
    threshold_pct     REAL NOT NULL CHECK (threshold_pct BETWEEN 5 AND 25),
    verdict           TEXT NOT NULL CHECK (verdict IN ('CHEAP','REASONABLE','EXPENSIVE')),
    model_version     TEXT NOT NULL
);

-- ---------------------------------------------------------------- view
-- The flat table the notebooks and the model read: one row per fare.
CREATE VIEW v_fare AS
SELECT f.fare_id, f.flight_date, f.days_left,
       a.name  AS airline, f.flight_no,
       sc.name AS source_city, dc.name AS destination_city, r.name AS route,
       f.departure_time, f.arrival_time, f.stops, f.via,
       ROUND(f.duration_minutes / 60.0, 2) AS duration_hours,
       f.travel_class, f.price_inr,
       raf.flights_per_day, raf.airlines AS route_airlines, raf.median_delay_min,
       raf.cancel_rate, raf.sched_duration_h
FROM fare f
JOIN airline a   ON a.airline_id = f.airline_id
JOIN route r     ON r.route_id   = f.route_id
JOIN city sc     ON sc.city_id   = r.source_city_id
JOIN city dc     ON dc.city_id   = r.destination_city_id
LEFT JOIN route_api_features raf ON raf.route_id = f.route_id;
